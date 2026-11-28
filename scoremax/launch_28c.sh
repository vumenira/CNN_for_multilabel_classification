#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="results/scoremax/logs/launch_28c.done"
[ -f "$MARK" ] && { echo "already launched"; exit 0; }
FT="python -m scoremax.finetune --epochs 6 --workers 2 --val-every 0 --crops 0 --save-emb 0 --mosaic 0.5"
CNXL="$FT --name cnxl384_in22k_m --model convnext_large.fb_in22k_ft_in1k_384 --size 384 --bs 12 --lr 6e-5"
CNXB="$FT --name cnxb384_m --model convnext_base.fb_in22k_ft_in1k_384 --size 384 --bs 24 --lr 1e-4"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-p --dir results/scoremax/kaggle_p \
  --gpu0 "$CNXL --folds 0,1,2" --gpu1 "$CNXL --folds 3,4" "$CNXB --folds 0,1"
scoremax/kg.sh kernels push -p "$ROOT/results/scoremax/kaggle_p" --accelerator NvidiaTeslaT4
date -u > "$MARK"
