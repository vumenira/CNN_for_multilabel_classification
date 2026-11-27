#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="results/scoremax/logs/launch_28.done"
[ -f "$MARK" ] && { echo "already launched"; exit 0; }
FT="python -m scoremax.finetune --epochs 6 --workers 2 --val-every 0 --crops 0 --save-emb 0 --mosaic 0.5 --pseudo scoremax/pseudo/r5.csv"
CNXL="$FT --name cnxl384_in22k_p5m --model convnext_large.fb_in22k_ft_in1k_384 --size 384 --bs 12 --lr 6e-5"
CLIPB="$FT --name cnxb_clip384_p5m --model convnext_base.clip_laion2b_augreg_ft_in12k_in1k_384 --size 384 --bs 24 --lr 1e-4"
EVAB="$FT --name eva02b448_p5m --model eva02_base_patch14_448.mim_in22k_ft_in22k_in1k --size 448 --bs 16 --lr 5e-5 --layer-decay 0.75"
IN22="$FT --name cnxb384_p5m_s7 --model convnext_base.fb_in22k_ft_in1k_384 --size 384 --bs 24 --lr 1e-4 --seed 7"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-l --dir results/scoremax/kaggle_l \
  --gpu0 "$CNXL --folds 4" "$CLIPB --folds 0,1,2" \
  --gpu1 "$CNXL --folds 3" "$CLIPB --folds 3,4"
.venv/bin/python scoremax/kaggle_job.py --slug scoremax-m --dir results/scoremax/kaggle_m \
  --gpu0 "$EVAB --folds 0,1,2" \
  --gpu1 "$EVAB --folds 3,4" "$IN22 --folds 0,1"
for k in l m; do
  scoremax/kg.sh kernels push -p "$ROOT/results/scoremax/kaggle_$k" --accelerator NvidiaTeslaT4
done
date -u > "$MARK"
