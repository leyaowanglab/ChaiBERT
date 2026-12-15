# -*- coding: utf-8 -*-
"""启动远程全量增强版训练: PPOR + 对比学习, 冲 macro-F1 0.9。"""
import paramiko
host="172.19.38.113"; user="huangfei"; pwd="leyaolab"
base="/data/dhf"
cli=paramiko.SSHClient(); cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
cli.connect(host, username=user, password=pwd, timeout=20)
def run(cmd, t=60):
    i,o,e=cli.exec_command(cmd, timeout=t)
    return o.read().decode("utf-8","replace")+e.read().decode("utf-8","replace")

# 远程全量: PPOR + 均衡对比学习, 5090 24GB, batch 16, 8 epoch
cmd = (
    f"cd {base} && nohup {base}/venv/bin/python train_30w20_single_v2.py "
    f"--data {base}/30w_2.0.json --model {base}/models/chinese-macbert-large "
    f"--epochs 8 --batch 16 --grad-accum 2 --max-len 96 "
    f"--over-sample --pooling last2 --loss ppor --ord-weight 1.0 "
    f"--beta 0.9999 --gamma 1.5 --contrastive-weight 0.3 "
    f"--seed 42 --tag 30w20_ppor_cont_s42 > {base}/train_ppor_cont.log 2>&1 & echo 'train pid:' $!"
)
print(run(cmd))
cli.close()