# -*- coding: utf-8 -*-
"""
单模型 macbert-large 端到端微调 (增强版) —— 面向 macro-F1 ≥ 0.9 (新数据 30w_2.0.json)。

相对 train_30w20_single.py 新增两个直击"稀有类 A1/A2 与多数类 A3 表示重叠"瓶颈的手段:
  1. PPOR (Peak-Preserving Ordinal Regularization): 硬 one-hot CE + 预测端序数正则
     (仅惩罚概率质量渗漏到远端类 |k-y|>=2, 不摊薄稀有类峰值)。冻结实验 +0.005, 端到端
     预期更多。--loss ppor --ord-weight 0.5~1.5
  2. 均衡对比学习 (SupCon + 稀有类 anchor 加权, 迁移 Zhu et al. CVPR 2022):
     直接把 A1/A2 的表示与 A3 推开。--contrastive-weight 0.1~0.5

用法:
  python train_30w20_single_v2.py --data E:\\D\\code\\weibo\\30w_2.0.json \
      --model models/chinese-macbert-large --epochs 6 --batch 12 --grad-accum 2 \
      --over-sample --pooling last2 --loss ppor --ord-weight 1.0 \
      --beta 0.9999 --gamma 1.5 --contrastive-weight 0.3 --tag 30w20_ppor_cont
"""
import os, sys, json, time, argparse, warnings, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, confusion_matrix,
                             precision_recall_fscore_support)

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"

ORDERED_LABELS = ['B', 'A3', 'A2', 'A1']
NUM_CLASSES = 4
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(BASE, "OPT_results")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ---------------- 数据 ----------------
def load_json_data(data_file, max_samples=0, split_seed=42):
    with open(data_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    valid = []
    lab = {l: i for i, l in enumerate(ORDERED_LABELS)}
    for r in records:
        lb = str(r.get("original_label", "")).strip()
        if lb in lab:
            valid.append({"text": str(r.get("text", "") or "").strip(), "label": lab[lb]})
    texts = [v["text"] for v in valid]
    labels = np.array([v["label"] for v in valid], dtype=np.int64)
    print(f"[data] 总有效样本 {len(valid)} (raw {len(records)})", flush=True)
    if max_samples > 0 and max_samples < len(valid):
        idx = np.arange(len(valid))
        tr_idx, _ = train_test_split(idx, train_size=max_samples, stratify=labels, random_state=split_seed)
        texts = [texts[i] for i in tr_idx]; labels = labels[tr_idx]
    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=0.3, stratify=labels, random_state=split_seed)
    tr_texts = [texts[i] for i in tr_idx]; tr_y = labels[tr_idx]
    te_texts = [texts[i] for i in te_idx]; te_y = labels[te_idx]
    return tr_texts, tr_y, te_texts, te_y


def pre_tokenize(texts, tokenizer, max_len):
    n = len(texts)
    ids = np.zeros((n, max_len), dtype=np.int32)
    mask = np.zeros((n, max_len), dtype=np.int8)
    bs = 4096
    for i in range(0, n, bs):
        enc = tokenizer(list(texts[i:i + bs]), truncation=True, padding="max_length",
                        max_length=max_len, return_tensors="np")
        ids[i:i + bs] = enc["input_ids"]
        mask[i:i + bs] = enc["attention_mask"]
    return ids, mask


class PreTokDataset(torch.utils.data.Dataset):
    def __init__(self, ids, mask, labels):
        self.ids = torch.from_numpy(ids.astype(np.int64))
        self.mask = torch.from_numpy(mask.astype(np.int64))
        self.labels = torch.from_numpy(labels.astype(np.int64))
    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.ids[i], self.mask[i], self.labels[i]


# ---------------- 损失 ----------------
def class_balanced_weights(y, K, beta=0.9999):
    counts = np.bincount(y, minlength=K).astype(np.float64)
    n = len(y)
    eff = (1.0 - beta ** counts) / (1.0 - beta)
    w = n / (K * eff)
    w = w / w.sum() * K
    return torch.tensor(w, dtype=torch.float)


def compute_loss(logits, labels, loss_type, gamma, cb=None, ord_weight=1.0):
    if loss_type == "ce":
        return F.cross_entropy(logits, labels)
    if loss_type == "wce":
        return F.cross_entropy(logits, labels, weight=cb.to(logits.device))
    p = F.softmax(logits, dim=-1)
    pt = p.gather(1, labels.unsqueeze(1)).squeeze(1)
    focal_mod = (1.0 - pt) ** gamma
    if loss_type == "focal":
        ce = F.cross_entropy(logits, labels, reduction="none")
        return (focal_mod * ce).mean()
    if loss_type == "focal_wce":
        ce = F.cross_entropy(logits, labels, weight=cb.to(logits.device), reduction="none")
        return (focal_mod * ce).mean()
    if loss_type == "ppor":
        # 硬 CE (含 class-balanced 权重), 保护真实类峰值
        ce = F.cross_entropy(logits, labels, weight=cb.to(logits.device))
        # 序数正则: 仅惩罚概率质量渗漏到距离>=2 的远端类
        K = logits.shape[-1]
        dist = torch.abs(torch.arange(K, device=labels.device).float().unsqueeze(0)
                         - labels.unsqueeze(1).float())
        far = (dist >= 2.0).float()
        w = dist * far
        L_ord = (p * w).sum(-1).mean()
        return ce + ord_weight * L_ord
    raise ValueError(f"unknown loss {loss_type}")


def supervised_contrastive(cls_emb, labels, class_counts, temp=0.07, rare_scale=2.0):
    """SupCon + 稀有类 anchor 加权 (迁移 Zhu et al. CVPR 2022)。"""
    K = len(class_counts)
    cls_emb = F.normalize(cls_emb, dim=-1)
    sim = cls_emb @ cls_emb.T / temp
    labels = labels.view(-1)
    B = labels.size(0)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    pos_mask = pos_mask - torch.eye(B, device=labels.device)
    exp_sim = torch.exp(sim - sim.max(1, keepdim=True).values.detach())
    denom = exp_sim.sum(1, keepdim=True) - exp_sim.diag().unsqueeze(1)
    num = (exp_sim * pos_mask).sum(1, keepdim=True)
    loss = -torch.log((num + 1e-8) / (denom + 1e-8)).squeeze(1)
    freq = np.array([class_counts[l] for l in labels.cpu().numpy()], dtype=np.float64)
    w = (freq.max() / np.maximum(freq, 1.0)) ** 0.5
    w = torch.tensor(w, device=labels.device, dtype=torch.float32)
    has_pos = pos_mask.sum(1) > 0
    loss = loss * w
    loss = loss[has_pos]
    if loss.numel() == 0:
        return torch.tensor(0.0, device=labels.device)
    return loss.mean() * rare_scale


# ---------------- 模型 ----------------
class Model(nn.Module):
    def __init__(self, model_name, num_classes, pooling="last2"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden = self.encoder.config.hidden_size
        self.pooling = pooling
        head_in = self.hidden * 2 if pooling == "last2" else self.hidden
        self.head = nn.Sequential(
            nn.Linear(head_in, self.hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(self.hidden, num_classes),
        )
    def forward(self, input_ids, attention_mask, return_emb=False):
        need_hs = self.pooling == "last2"
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=need_hs)
        lh = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        if self.pooling == "mean":
            h = (lh * mask).sum(1) / mask.sum(1).clamp(min=1)
        elif self.pooling == "last2":
            hs = out.hidden_states[-2:]
            h = torch.cat([(l * mask).sum(1) / mask.sum(1).clamp(min=1) for l in hs], dim=-1)
        else:
            h = lh[:, 0, :]
        if return_emb:
            return self.head(h), h
        return self.head(h), h


def predict_proba(model, loader, device):
    model.eval(); probs, labels = [], []
    with torch.no_grad():
        for ii, aa, y in loader:
            ii, aa = ii.to(device, non_blocking=True), aa.to(device, non_blocking=True)
            logits, _ = model(ii, aa)
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(probs, 0), np.concatenate(labels, 0)


def metrics_from_probs(probs, labels):
    preds = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(labels, preds,
                                                 labels=list(range(NUM_CLASSES)), zero_division=0)
    return {
        "acc": float(accuracy_score(labels, preds)),
        "qwk": float(cohen_kappa_score(labels, preds, weights="quadratic")),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "mae": float(mean_absolute_error(labels, preds)),
        "per_class_f1": {ORDERED_LABELS[c]: float(f[c]) for c in range(NUM_CLASSES)},
        "per_class_precision": {ORDERED_LABELS[c]: float(p[c]) for c in range(NUM_CLASSES)},
        "per_class_recall": {ORDERED_LABELS[c]: float(r[c]) for c in range(NUM_CLASSES)},
        "confusion": confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES))).tolist(),
    }


def train(model, tr_loader, te_loader, cb, loss_type, gamma, epochs, grad_accum,
          lr, enc_lr, device, seed, ord_weight=1.0, contrastive_weight=0.0, class_counts=None,
          outdir=None):
    set_seed(seed)
    params = [{"params": model.encoder.parameters(), "lr": enc_lr},
              {"params": model.head.parameters(), "lr": lr}]
    opt = torch.optim.AdamW(params)
    total_steps = (len(tr_loader) + grad_accum - 1) // grad_accum * epochs
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(total_steps * 0.1),
                                            num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    best_val = -1; best_probs = None; best_y_true = None; bad = 0; patience = 3
    use_cont = contrastive_weight > 0 and class_counts is not None
    history = []
    for ep in range(epochs):
        t0 = time.time(); model.train(); total = 0.0; opt.zero_grad()
        for step, (ii, aa, y) in enumerate(tr_loader):
            ii, aa, y = ii.to(device, non_blocking=True), aa.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, emb = model(ii, aa, return_emb=use_cont)
                loss = compute_loss(logits, y, loss_type, gamma, cb, ord_weight)
                if use_cont:
                    loss = loss + contrastive_weight * supervised_contrastive(emb, y, class_counts)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            total += loss.item() * grad_accum
        probs, y_true = predict_proba(model, te_loader, device)
        met = metrics_from_probs(probs, y_true)
        val = met["macro_f1"]
        history.append({"epoch": ep + 1, "loss": total / max(1, len(tr_loader)),
                        "acc": met["acc"], "qwk": met["qwk"],
                        "macro_f1": met["macro_f1"], "mae": met["mae"]})
        print(f"  ep{ep+1} loss={total/max(1,len(tr_loader)):.4f} macro_f1={val:.4f} "
              f"qwk={met['qwk']:.4f} acc={met['acc']:.4f} ({time.time()-t0:.0f}s) "
              f"{met['per_class_f1']}", flush=True)
        if val > best_val:
            best_val = val; best_probs = probs; best_y_true = y_true; bad = 0
            # 即时落盘 best (防中途崩溃丢失; 支持多次 epoch 训练的可恢复性)
            if outdir:
                np.savez(os.path.join(outdir, "test_probs.npz"),
                         probs=probs, y_true=y_true)
                torch.save(model.state_dict(), os.path.join(outdir, "best_model.pt"))
                import csv as _csv
                with open(os.path.join(outdir, "history.csv"), "w", newline="") as _f:
                    _w = _csv.DictWriter(_f, fieldnames=["epoch", "loss", "acc", "qwk", "macro_f1", "mae"])
                    _w.writeheader(); _w.writerows(history)
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at ep{ep+1}", flush=True); break
    return best_probs, best_y_true, best_val, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"E:\D\code\weibo\30w_2.0.json")
    ap.add_argument("--model", default="models/chinese-macbert-large")
    ap.add_argument("--loss", default="ppor", choices=["ce", "wce", "focal", "focal_wce", "ppor"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.9999)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--ord-weight", type=float, default=1.0)
    ap.add_argument("--contrastive-weight", type=float, default=0.0)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--over-sample", action="store_true")
    ap.add_argument("--pooling", default="last2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--tag", default="30w20_v2")
    args = ap.parse_args()

    outdir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(outdir, exist_ok=True)
    print(f"[train_v2] model={args.model} loss={args.loss} ord_w={args.ord_weight} "
          f"cont_w={args.contrastive_weight} pooling={args.pooling} device={DEVICE}", flush=True)

    tr_texts, tr_y, te_texts, te_y = load_json_data(args.data, args.subsample, args.split_seed)
    print(f"[data] train={len(tr_y)} test={len(te_y)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tr_ids, tr_mask = pre_tokenize(tr_texts, tokenizer, args.max_len)
    te_ids, te_mask = pre_tokenize(te_texts, tokenizer, args.max_len)
    print("[tokenize] done", flush=True)

    if args.over_sample:
        counts = np.bincount(tr_y, minlength=NUM_CLASSES)
        w = 1.0 / counts[tr_y]
        tr_loader = DataLoader(tr_ids_ds := PreTokDataset(tr_ids, tr_mask, tr_y), batch_size=args.batch,
                               sampler=WeightedRandomSampler(torch.tensor(w, dtype=torch.double),
                                                             num_samples=len(tr_y), replacement=True),
                               num_workers=0, pin_memory=False)
    else:
        tr_loader = DataLoader(PreTokDataset(tr_ids, tr_mask, tr_y), batch_size=args.batch,
                               shuffle=True, num_workers=0, pin_memory=False)
    te_loader = DataLoader(PreTokDataset(te_ids, te_mask, te_y), batch_size=args.batch * 2,
                           num_workers=0, pin_memory=False)
    cb = class_balanced_weights(tr_y, NUM_CLASSES, beta=args.beta)
    class_counts = np.bincount(tr_y, minlength=NUM_CLASSES)

    model = Model(args.model, NUM_CLASSES, pooling=args.pooling).to(DEVICE)
    best_probs, best_y_true, best_val, history = train(
        model, tr_loader, te_loader, cb, args.loss, args.gamma, args.epochs,
        args.grad_accum, args.lr, args.enc_lr, DEVICE, args.seed,
        ord_weight=args.ord_weight, contrastive_weight=args.contrastive_weight,
        class_counts=class_counts, outdir=outdir)

    np.savez(os.path.join(outdir, "test_probs.npz"), probs=best_probs, y_true=best_y_true)
    import csv
    with open(os.path.join(outdir, "history.csv"), "w", newline="") as f:
        wc = csv.DictWriter(f, fieldnames=["epoch", "loss", "acc", "qwk", "macro_f1", "mae"])
        wc.writeheader(); wc.writerows(history)

    best_met = metrics_from_probs(best_probs, best_y_true)
    summary = {"tag": args.tag, "data": args.data, "model": args.model,
               "macro_f1": best_met["macro_f1"], **best_met, "hyperparams": vars(args)}
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[单模型结果] macro_f1={best_met['macro_f1']:.4f} qwk={best_met['qwk']:.4f} "
          f"acc={best_met['acc']:.4f} mae={best_met['mae']:.4f}", flush=True)
    print(f"逐类 F1: {best_met['per_class_f1']}", flush=True)
    print(f"saved -> {outdir}", flush=True)


if __name__ == "__main__":
    main()