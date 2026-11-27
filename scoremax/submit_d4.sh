#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="results/scoremax/logs/submit_d4.done"
[ -f "$MARK" ] && { echo "already submitted"; exit 0; }
[ "$(date -u +%F)" = "2026-11-28" ] || { echo "not 28.11 UTC yet"; exit 0; }
.venv/bin/python -W ignore -m scoremax.build_d4 || exit 1
date -u > "$MARK"
sub() {
  scoremax/kg.sh competitions submit -q -c cats-and-dogs -f "$ROOT/results/scoremax/subs/$1.csv" -m "$2"
  sleep 20
}
sub d4_D_evab_in22k_t40 "d4 D: EVA02-B (base, r3, r5) + ConvNeXt-B in22k (base, r5), prob-mean, thr 0.4, open decode"
sub d4_C_noEvaL_t40 "d4 C: all families except EVA02-L, prob-mean, thr 0.4, open decode"
sub d4_A_clean_mix_t30 "d4 A: no pseudo-labels: EVA02-B, EVA02-L, CLIP-ConvNeXt-B, ConvNeXt-B in22k, thr 0.3, open decode"
sub d4_B_all10_t40 "d4 B: all 10 families, prob-mean, thr 0.4, open decode"
sub d4_E_evab_cnx_t50 "d4 E: EVA02-B + all ConvNeXt families, prob-mean, thr 0.5, open decode"
sleep 60
scoremax/kg.sh competitions submissions -c cats-and-dogs | head -9
