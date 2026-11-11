#!/usr/bin/env bash
# Killed network vs EcoScape vs Omniscape on BBS (exp_bbs_compare.py), all three species.
set -u
cd "$(dirname "$0")"
LOG=logs/overnight
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
echo "$(date '+%F %T')  START compare (limit 90m)" | tee -a $LOG/STATUS
nice -n 15 timeout --signal=INT --kill-after=60 90m uv run python -u exp_bbs_compare.py \
  ~/Data/ecoscape/extracted/data ~/Data/ecoscape/derived ~/Data/ecoscape/bbs \
  acowoo,stejay,pilwoo > $LOG/compare.log 2>&1
rc=$?
[ $rc -eq 0 ] && echo "$(date '+%F %T')  DONE  compare; summary: results_compare_summary.txt" | tee -a $LOG/STATUS \
              || echo "$(date '+%F %T')  FAIL  compare (exit $rc, see $LOG/compare.log)" | tee -a $LOG/STATUS
