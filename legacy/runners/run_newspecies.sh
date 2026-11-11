#!/usr/bin/env bash
# Second unattended queue (10 Nov 2026): BBS-only new species on the eastern region.
# Waits for run_overnight.sh to finish, then one species per process (hard limit each),
# low priority, capped threads and MPS memory, 2 min cooldown between GPU jobs.
# Resumable: finished species are skipped. Progress: logs/overnight/STATUS.
#
# Run: cd numerics && nohup caffeinate -i -s ./run_newspecies.sh >> logs/overnight/runner.log 2>&1 &
set -u
cd "$(dirname "$0")"
DATA=~/Data/ecoscape/extracted/data
DERIVED=~/Data/ecoscape/derived
BBS=~/Data/ecoscape/bbs
LOG=logs/overnight
mkdir -p "$LOG"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5

status() { echo "$(date '+%F %T')  $*" | tee -a "$LOG/STATUS"; }
job() {  # job <name> <timeout> <command...>
  local name=$1 limit=$2; shift 2
  status "START $name (limit $limit)"
  nice -n 15 timeout --signal=INT --kill-after=60 "$limit" "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  case $rc in
    0) status "DONE  $name" ;;
    124|130) status "TIMEOUT $name (partial output in $LOG/$name.log)" ;;
    *) status "FAIL  $name (exit $rc, see $LOG/$name.log)" ;;
  esac
}

while pgrep -f run_overnight.sh > /dev/null; do sleep 60; done
status "newspecies queue started"
sleep 300   # cooldown after the nonlinear GPU jobs

# A. All species, range = P0 detections + 100 km. pilwoo first (control: eBird pick theta 1, d 2.625).
ALL="pilwoo rebwoo tuftit whbnut woothr ovenbi acafly haiwoo scatan carchi dowwoo reevir eawpew bawwar hoowar wewwar kenwar cerwar louwat yetvir veery btnwar grcfly blujay"
for sp in $ALL; do
  job "new_$sp" 40m uv run python -u exp_bbs_newspecies.py "$DATA" "$DERIVED" "$BBS" "$sp"
  sleep 120
done
uv run python summarize_newspecies.py > /dev/null 2>&1 && status "summary: results_new_summary.txt"

# B. Range sensitivity on a subset: 50 km and 200 km buffers.
SUB="pilwoo rebwoo tuftit woothr ovenbi cerwar"
for km in 50 200; do
  for sp in $SUB; do
    RANGE_KM=$km job "new_${sp}_range$km" 40m uv run python -u exp_bbs_newspecies.py "$DATA" "$DERIVED" "$BBS" "$sp"
    sleep 120
  done
  uv run python summarize_newspecies.py "_range$km" > /dev/null 2>&1 && status "summary: results_new_summary_range$km.txt"
done
status "newspecies queue finished"
