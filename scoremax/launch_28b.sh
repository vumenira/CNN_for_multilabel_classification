#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="results/scoremax/logs/launch_28b.done"
[ -f "$MARK" ] && { echo "already launched"; exit 0; }
FT="python -m scoremax.finetune --epochs 6 --workers 2 --val-every 0 --crops 0 --save-emb 0 --mosaic 0.5 --pseudo scoremax/pseudo/r5.csv"
V2="$FT --name cnxv2b384_p5m --model convnextv2_base.fcmae_ft_in22k_in1k_384 --size 384 --bs 12 --lr 6e-5"
VIT="$FT --name vitb_augreg384_p5m --model vit_base_patch16_384.augreg_in21k_ft_in1k --size 384 --bs 24 --lr 5e-5 --layer-decay 0.75"
CNXL="$FT --name cnxl384_in22k_p5m_s7 --model convnext_large.fb_in22k_ft_in1k_384 --size 384 --bs 12 --lr 6e-5 --seed 7"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-n --dir results/scoremax/kaggle_n \
  --gpu0 "$V2 --folds 0,1,2" --gpu1 "$V2 --folds 3,4"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-o --dir results/scoremax/kaggle_o \
  --gpu0 "$VIT --folds 0,1,2,3,4" --gpu1 "$CNXL --folds 0,1"
for k in n o; do
  scoremax/kg.sh kernels push -p "$ROOT/results/scoremax/kaggle_$k" --accelerator NvidiaTeslaT4
done
date -u > "$MARK"
