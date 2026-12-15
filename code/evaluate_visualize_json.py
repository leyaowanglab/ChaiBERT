# -*- coding: utf-8 -*-
"""
JSON 数据版评估与可视化: 复用 evaluate_visualize.py 的绘图函数,
但数据分布图 / 逐样本预测表改为读取 30w_2.0.json (字段 text/original_label)。

产出 (与旧版图像风格 100% 一致):
  - metrics_summary.json
  - roc_curves.png / pr_curves.png / confusion_matrices.png
  - training_history.png
  - data_distribution.png
  - classification_report.txt / test_predictions.xlsx

用法:
  python evaluate_visualize_json.py --dir OPT_results/30w20_full \
      --data E:\\D\\code\\weibo\\30w_2.0.json --split-seed 42
"""
import os, sys, json, argparse, warnings
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error, confusion_matrix,
                             precision_recall_fscore_support, classification_report)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_visualize import (compute_metrics, plot_roc, plot_pr, plot_confusion,
                                plot_history, ORDERED_LABELS)

warnings.filterwarnings("ignore")
K = 4


def load_json_valid(data_file):
    with open(data_file, "r", encoding="utf-8") as f:
        records = json.load(f)
    lab = {l: i for i, l in enumerate(ORDERED_LABELS)}
    texts, labels = [], []
    for r in records:
        lb = str(r.get("original_label", "")).strip()
        if lb in lab:
            texts.append(str(r.get("text", "") or "").strip())
            labels.append(lab[lb])
    return texts, np.array(labels, dtype=np.int64)


def subsample_idx(labels, n, seed):
    if n > 0 and n < len(labels):
        idx = np.arange(len(labels))
        tr_idx, _ = train_test_split(idx, train_size=n, stratify=labels, random_state=seed)
        return tr_idx
    return np.arange(len(labels))


def plot_data_distribution_json(texts, labels, split_seed, out_dir, subsample=0):
    idx = subsample_idx(labels, subsample, split_seed) if subsample > 0 else np.arange(len(labels))
    lab_sub = labels[idx]
    tr_idx, te_idx = train_test_split(np.arange(len(lab_sub)), test_size=0.3,
                                      stratify=lab_sub, random_state=split_seed)
    tr_y = lab_sub[tr_idx]; te_y = lab_sub[te_idx]
    x = np.arange(K); width = 0.35
    tr_c = [int((tr_y == i).sum()) for i in range(K)]
    te_c = [int((te_y == i).sum()) for i in range(K)]
    fig, ax = plt.subplots(figsize=(8, 5))
    r1 = ax.bar(x - width/2, tr_c, width, label="Train")
    r2 = ax.bar(x + width/2, te_c, width, label="Test")
    ax.set_ylabel("Samples"); ax.set_title("Class Distribution (stratified 70/30)")
    ax.set_xticks(x); ax.set_xticklabels(ORDERED_LABELS); ax.legend()
    ax.bar_label(r1, padding=2); ax.bar_label(r2, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "data_distribution.png"), dpi=300); plt.close()
    return {ORDERED_LABELS[i]: tr_c[i] for i in range(K)}, \
           {ORDERED_LABELS[i]: te_c[i] for i in range(K)}


def write_test_predictions_json(texts, labels, split_seed, y_true, y_pred, out_dir, subsample=0):
    idx = subsample_idx(labels, subsample, split_seed) if subsample > 0 else np.arange(len(labels))
    lab_sub = labels[idx]
    txt_sub = [texts[i] for i in idx]
    _, te_idx = train_test_split(np.arange(len(lab_sub)), test_size=0.3,
                                 stratify=lab_sub, random_state=split_seed)
    te_texts = [txt_sub[i] for i in te_idx]
    assert len(te_texts) == len(y_true), f"test 行数不一致: {len(te_texts)} vs {len(y_true)}"
    import pandas as pd
    out = pd.DataFrame({
        "文本": te_texts,
        "原始标签": [ORDERED_LABELS[int(y)] for y in y_true],
        "预测标签": [ORDERED_LABELS[int(p)] for p in y_pred],
        "是否正确": ["正确" if t == p else "错误" for t, p in zip(y_true, y_pred)],
    })
    path = os.path.join(out_dir, "test_predictions.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        out.to_excel(w, index=False, sheet_name="测试集预测")
        ws = w.sheets["测试集预测"]
        ws.auto_filter.ref = f"A1:D{len(out)+1}"; ws.freeze_panes = "A2"
        for c in range(1, 5):
            ws.cell(row=1, column=c).font = ws.cell(row=1, column=c).font.copy(bold=True)
        ws.column_dimensions["A"].width = 60
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--data", default=r"E:\D\code\weibo\30w_2.0.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--subsample", type=int, default=0)
    args = ap.parse_args()
    out_dir = args.out or args.dir
    os.makedirs(out_dir, exist_ok=True)

    z = np.load(os.path.join(args.dir, "test_probs.npz"))
    probs = z["probs"]; y_true = z["y_true"]
    y_pred = probs.argmax(1)
    print(f"probs {probs.shape}, y_true {y_true.shape}")

    met = compute_metrics(y_true, y_pred, probs)
    aucs = plot_roc(y_true, probs, out_dir, ORDERED_LABELS)
    aps = plot_pr(y_true, probs, out_dir, ORDERED_LABELS)
    plot_confusion(y_true, y_pred, out_dir, ORDERED_LABELS)
    hist = plot_history(os.path.join(args.dir, "history.csv"), out_dir)

    # JSON 版分布图 + 预测表
    texts, labels = load_json_valid(args.data)
    tr_dist, te_dist = plot_data_distribution_json(texts, labels, args.split_seed, out_dir, args.subsample)
    report = classification_report(y_true, y_pred, target_names=ORDERED_LABELS, digits=4)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    pred_path = write_test_predictions_json(texts, labels, args.split_seed, y_true, y_pred,
                                            out_dir, args.subsample)
    print(f"test_predictions -> {pred_path}")

    summary = {"metrics": met, "roc_auc": aucs, "pr_ap": aps,
               "class_distribution": {"train": tr_dist, "test": te_dist},
               "n_test": int(len(y_true))}
    with open(os.path.join(out_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nmacro_f1={met['macro_f1']:.4f} qwk={met['qwk']:.4f} acc={met['acc']:.4f} mae={met['mae']:.4f}")
    print(f"per-class F1: {met['per_class_f1']}")
    print(f"ROC AUC: {aucs}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()