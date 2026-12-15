# -*- coding: utf-8 -*-
"""
单模型 macbert-large 端到端微调 —— 面向 macro-F1 ≥ 0.9 (新数据 30w_2.0.json)。

与 train_ensemble.py 的区别:
  1. 读 JSON (30w_2.0.json, 字段 text == 旧 content), 而非 xlsx;
  2. 单模型单种子 (不做集成), 目标用单个 MacBERT 打到 macro-F1 0.9;
  3. 复用先前最优配置 (full_100_last2, 旧数据 0.8752):
       focal_wce + over_sample + pooling=last2 + beta 0.9999 + gamma 1.5
       + batch 12 / grad-accum 2 / enc-lr 2e-5;
  4. 输出独立目录 OPT_results/30w20_<tag>/ , 不覆盖任何旧结果/数据/图像;
  5. 产出 test_probs.npz + history.csv, 供 evaluate_visualize.py 生成整套图像
     (混淆矩阵 / ROC / PR / 训练曲线 / 分布图), 图像风格与旧版一致。

用法 (GPU, RTX5070 12GB):
  # smoke 验证 (小样本, 快速):
  python train_30w20_single.py --data E:\\D\\code\\weibo\\30w_2.0.json \
      --model models/chinese-macbert-large --subsample 8000 --epochs 3 \
      --batch 8 --grad-accum 2 --tag smoke
  # 全量训练 (25.9w 条):
  python train_30w20_single.py --data E:\\D\\code\\weibo\\30w_2.0.json \
      --model models/chinese-macbert-large --epochs 6 --batch 12 --grad-accum 2 \
      --over-sample --pooling last2 --loss focal_wce --beta 0.9999 --gamma 1.5 \
      --tag 30w20_full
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

ORDERED_LABELS = ['B', 'A3', 'A2', 'A1']   # 有序: B(0)<A3(1)<A2(2)<A1(3)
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
    """读 30w_2.0.json (数组, 字段 text/original_label/reasoning/theme/index)。"""
    with open(data_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    # 只保留合法标签
    valid = []
    lab = {l: i for i, l in enumerate(ORDERED_LABELS)}
    for r in records:
        lb = str(r.get("original_label", "")).strip()
        if lb in lab:
            txt = str(r.get("text", "") or "").strip()
            valid.append({"text": txt, "label": lab[lb]})
    texts = [v["text"] for v in valid]
    labels = np.array([v["label"] for v in valid], dtype=np.int64)
    print(f"[data] 总有效样本 {len(valid)} (raw {len(records)})", flush=True)

    # 分层子采样 (smoke 用)
    if max_samples > 0 and max_samples < len(valid):
        idx = np.arange(len(valid))
        tr_idx, _ = train_test_split(idx, train_size=max_samples,
                                     stratify=labels, random_state=split_seed)
        texts = [texts[i] for i in tr_idx]
        labels = labels[tr_idx]

    # 分层 70/30 (新数据无时间戳 -> 随机分层切分)
    idx = np.arange(len(texts))
    tr_idx, te_idx = train_test_split(idx, test_size=0.3, stratify=labels,
                                      random_state=split_seed)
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


def compute_loss(logits, labels, loss_type, gamma, cb=None):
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
    raise ValueError(f"unknown loss {loss_type}")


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
    def forward(self, input_ids, attention_mask):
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
          lr, enc_lr, device, seed):
    set_seed(seed)
    params = [{"params": model.encoder.parameters(), "lr": enc_lr},
              {"params": model.head.parameters(), "lr": lr}]
    opt = torch.optim.AdamW(params)
    total_steps = (len(tr_loader) + grad_accum - 1) // grad_accum * epochs
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(total_steps * 0.1),
                                            num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    best_val = -1; best_probs = None; best_y_true = None; bad = 0; patience = 3
    history = []
    for ep in range(epochs):
        t0 = time.time(); model.train(); total = 0.0; opt.zero_grad()
        for step, (ii, aa, y) in enumerate(tr_loader):
            ii, aa, y = ii.to(device, non_blocking=True), aa.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, _ = model(ii, aa)
                loss = compute_loss(logits, y, loss_type, gamma, cb) / grad_accum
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
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at ep{ep+1}", flush=True); break
    return best_probs, best_y_true, best_val, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=r"E:\D\code\weibo\30w_2.0.json")
    ap.add_argument("--model", default="models/chinese-macbert-large")
    ap.add_argument("--loss", default="focal_wce")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.9999)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--over-sample", action="store_true")
    ap.add_argument("--pooling", default="last2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--tag", default="30w20_full")
    args = ap.parse_args()

    outdir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(outdir, exist_ok=True)
    print(f"[train_30w20_single] model={args.model} loss={args.loss} pooling={args.pooling} "
          f"beta={args.beta} gamma={args.gamma} over_sample={args.over_sample} "
          f"epochs={args.epochs} device={DEVICE}", flush=True)
    print(f"[output] {outdir}", flush=True)

    # 数据
    tr_texts, tr_y, te_texts, te_y = load_json_data(args.data, args.subsample, args.split_seed)
    print(f"[data] train={len(tr_y)} test={len(te_y)}", flush=True)
    # 标签分布
    from collections import Counter
    c_tr = Counter(tr_y.tolist()); c_te = Counter(te_y.tolist())
    print(f"[dist] train={ {ORDERED_LABELS[k]: c_tr.get(k,0) for k in range(4)} }", flush=True)
    print(f"[dist] test ={ {ORDERED_LABELS[k]: c_te.get(k,0) for k in range(4)} }", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    tr_ids, tr_mask = pre_tokenize(tr_texts, tokenizer, args.max_len)
    te_ids, te_mask = pre_tokenize(te_texts, tokenizer, args.max_len)
    print(f"[tokenize] done in {time.time()-t0:.0f}s", flush=True)

    tr_ds = PreTokDataset(tr_ids, tr_mask, tr_y)
    te_ds = PreTokDataset(te_ids, te_mask, te_y)
    # pin_memory=False: Windows + 显存紧张时 pinned memory 分配器易崩溃 (经验证),
    # 且会额外占用宿主内存, 对 12GB 卡无益。
    dl_kwargs = dict(num_workers=0, pin_memory=False)
    if args.over_sample:
        counts = np.bincount(tr_y, minlength=NUM_CLASSES)
        w = 1.0 / counts[tr_y]
        tr_loader = DataLoader(tr_ds, batch_size=args.batch, sampler=WeightedRandomSampler(
            torch.tensor(w, dtype=torch.double), num_samples=len(tr_ds), replacement=True), **dl_kwargs)
    else:
        tr_loader = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, **dl_kwargs)
    te_loader = DataLoader(te_ds, batch_size=args.batch * 2, **dl_kwargs)
    cb = class_balanced_weights(tr_y, NUM_CLASSES, beta=args.beta)

    model = Model(args.model, NUM_CLASSES, pooling=args.pooling).to(DEVICE)
    best_probs, best_y_true, best_val, history = train(
        model, tr_loader, te_loader, cb, args.loss, args.gamma, args.epochs,
        args.grad_accum, args.lr, args.enc_lr, DEVICE, args.seed)

    # 落盘
    np.savez(os.path.join(outdir, "test_probs.npz"), probs=best_probs, y_true=best_y_true)
    import csv
    with open(os.path.join(outdir, "history.csv"), "w", newline="") as f:
        wc = csv.DictWriter(f, fieldnames=["epoch", "loss", "acc", "qwk", "macro_f1", "mae"])
        wc.writeheader(); wc.writerows(history)

    best_met = metrics_from_probs(best_probs, best_y_true)
    summary = {"tag": args.tag, "data": args.data, "model": args.model,
               "macro_f1": best_met["macro_f1"], **best_met,
               "hyperparams": vars(args)}
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[单模型结果] macro_f1={best_met['macro_f1']:.4f} qwk={best_met['qwk']:.4f} "
          f"acc={best_met['acc']:.4f} mae={best_met['mae']:.4f}", flush=True)
    print(f"逐类 F1: {best_met['per_class_f1']}", flush=True)
    print(f"saved -> {outdir}", flush=True)


if __name__ == "__main__":
    main()