#!/usr/bin/env bash
# Light unattended experiment queue (10 Nov 2026). One job at a time, CPU threads capped,
# low priority, cooldown between GPU jobs, hard timeout per job; a failed job does not stop
# the queue. Logs: logs/overnight/<job>.log, progress: logs/overnight/STATUS.
#
# Run: cd numerics && nohup ./run_overnight.sh > logs/overnight/runner.log 2>&1 &
set -u
cd "$(dirname "$0")"
DATA=~/Data/ecoscape/extracted/data
DERIVED=~/Data/ecoscape/derived
BBS=~/Data/ecoscape/bbs
TIGER=$DATA/terrain_inputs/tl_2023_us_state/tl_2023_us_state.shp
LOG=logs/overnight
mkdir -p "$LOG"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5  # cap MPS memory (low must not exceed high)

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

cool() { status "cooldown $1 s"; sleep "$1"; }

status "queue started"
# 1. CPU only, cached continental rasters: scale sweep, 2012-18 -> 2019-25 transfer, population change.
if [ -z "${SKIP_PERIODS:-}" ]; then   # SKIP_PERIODS=1 runs only the GPU jobs
  for sp in acowoo stejay pilwoo; do
    job "periods_$sp" 30m uv run python -u exp_bbs_periods.py "$DERIVED" "$BBS" "$sp"
  done
  cool 60
fi
# 2. MPS: nonlinear settlement models (only stejay has been run). pilwoo: short dispersal, many states.
job nl_pilwoo 100m uv run python -u exp_nl_species.py "$DATA/US-Conform" "$DERIVED" "$BBS" "$TIGER" pilwoo
cool 600
# 3. MPS: acowoo has d = 180, so walks are long; capped, may time out.
job nl_acowoo 90m uv run python -u exp_nl_species.py "$DATA/US-Conform" "$DERIVED" "$BBS" "$TIGER" acowoo
status "queue finished"
