# CCSMC-BERT 


## 一、内容

```
CCSMC-BERT/
├── code/                        # 训练与评估脚本
│   ├── train_30w20_single_v2.py   # ★ 真实训练脚本
│   ├── train_30w20_single.py      # 远程版训练脚本
│   └── start_remote_train.py      # 远程 PPOR 对比实验启动脚本
├── model/                       # 预训练编码器权重 + tokenizer
│   ├── pytorch_model.bin          # 1.31GB，MacBERT-large 原始权重
│   ├── config.json / tokenizer.json / tokenizer_config.json
│   ├── vocab.txt / special_tokens_map.json / added_tokens.json
├── data/
│   └── 30w_2.0.json              # 训练数据（n=259,813，DeepSeek 标注）
├── results/                     # 完整训练产物
│   ├── best_model.pt             # ★ 微调后的最终模型权重（1.31GB）
│   ├── summary.json              # 超参 + 逐类指标
│   ├── metrics_summary.json      # 完整指标 + ROC-AUC + AP + 混淆矩阵
│   ├── history.csv               # 逐 epoch 训练曲线
│   ├── classification_report.txt # sklearn 分类报告
│   ├── test_probs.npz            # 测试集概率 + 真实标签
│   ├── test_predictions.xlsx     # 逐样本预测表
│   └── *.png                     # ROC/PR/混淆矩阵/训练曲线/数据分布图           
└── README.md                    # 本文件
```

---

## 二、任务与模型

- **任务**：中国新浪微博文本 4 分类
  `B(0)  A3(1)  A2(2)  A1(3)`
- **数据**：`30w_2.0.json`，n = 259,813（A1 5,818 / A2 20,030 / A3 168,512 / B 65,453）
- **骨干**：`hfl/chinese-macbert-large`（24 层，d=1024，16 头）
- **读出头**：last-2 层 masked mean pooling（拼接成 2048 维）→ 两层分类头
  （2048 → 1024 [GELU+dropout 0.1] → 4）

## 三、训练配置

> **训练脚本 = `train_30w20_single_v2.py`**

```bash
python train_30w20_single_v2.py \
  --data E:\D\code\weibo\30w_2.0.json \
  --model models\chinese-macbert-large \
  --loss focal_wce --epochs 6 --batch 12 --grad-accum 2 --max-len 160 \
  --over-sample --pooling last2 --beta 0.9999 --gamma 1.5 \
  --ord-weight 1.0 --contrastive-weight 0.0 --seed 100 --tag 30w20_full_m160_s100_w
```

| 超参 | 值 |
|---|---|
| loss | focal_wce（class-balanced focal） |
| epochs | 6 |
| batch / grad_accum | 12 / 2 |
| max_len | 160 |
| 采样 | WeightedRandomSampler 均衡过采样（over-sample） |
| pooling | last2（最后两层 masked mean pooling 拼接） |
| beta (CB 权重) | 0.9999 |
| gamma (focal) | 1.5 |
| 学习率 | enc 2e-5 / head 2e-3（AdamW + linear warmup + grad clip 1.0） |
| 切分 | 分层 70/30，split_seed 42（测试集 n = 77,944） |
| seed | 100 |

## 四、性能

| 指标 | 值 |
|---|---|
| Accuracy | **93.86%** |
| macro-F1 | **0.8663** |
| QWK | 0.8237 |
| MAE | 0.0851 |
| macro ROC-AUC | 0.9796 |
| micro ROC-AUC | 0.9898 |
| macro AP | 0.9045 |

逐类（B / A3 / A2 / A1）：

| 类 | F1 | Precision | Recall | ROC-AUC | AP |
|---|---|---|---|---|---|
| B | 0.9218 | 0.9235 | 0.9201 | 0.9895 | 0.9715 |
| A3 | 0.9657 | 0.9646 | 0.9667 | 0.9898 | 0.9940 |
| A2 | 0.8157 | 0.8102 | 0.8213 | 0.9706 | 0.8691 |
| A1 | 0.7619 | 0.7905 | 0.7352 | 0.9723 | 0.7844 |

## 五、步骤

```bash
# 环境
pip install torch transformers scikit-learn pandas openpyxl

# 训练
python code/train_30w20_single_v2.py \
  --data data/30w_2.0.json \
  --model model \
  --loss focal_wce --epochs 6 --batch 12 --grad-accum 2 --max-len 160 \
  --over-sample --pooling last2 --beta 0.9999 --gamma 1.5 \
  --ord-weight 1.0 --contrastive-weight 0.0 --seed 100 \
  --split-seed 42 --tag 30w20_full_m160_s100_w
```

