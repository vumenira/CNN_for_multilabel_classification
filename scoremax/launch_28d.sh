#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="results/scoremax/logs/launch_28d.done"
[ -f "$MARK" ] && { echo "already launched"; exit 0; }
FT="python -m scoremax.finetune --epochs 6 --workers 2 --val-every 0 --crops 0 --save-emb 0 --mosaic 0.5 --model convnext_large.fb_in22k_ft_in1k_384 --size 384 --bs 12 --lr 6e-5"
A="$FT --name cnxl384_in22k_p5a --pseudo scoremax/pseudo/r5a.csv"
B="$FT --name cnxl384_in22k_p5b --pseudo scoremax/pseudo/r5b.csv"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-q --dir results/scoremax/kaggle_q \
  --gpu0 "$A --folds 0,1,2" --gpu1 "$B --folds 0,1,2"
scoremax/kg.sh kernels push -p "$ROOT/results/scoremax/kaggle_q" --accelerator NvidiaTeslaT4
date -u > "$MARK"
