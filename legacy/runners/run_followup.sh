#!/usr/bin/env bash
# Third queue (10 Nov 2026, revised), after run_overnight.sh and run_newspecies.sh finish.
# 1. Backfill absolute metrics (D2, Spearman rho, AUROC) for species finished before they were
#    added: exp_bbs_newspecies.py skips species whose results already contain them.
# 2. Extended grid (theta up to 4, d up to 45) for species whose P0 pick hit the grid edge.
# 3. Nonlinear settlement at lower s (nl_pilwoo picked s = 0.05, the grid edge; its pick + habitat
#    amount scored +199.5 on BBS against +170.5 for network pick + habitat amount).
set -u
cd "$(dirname "$0")"
DATA=~/Data/ecoscape/extracted/data
DERIVED=~/Data/ecoscape/derived
BBS=~/Data/ecoscape/bbs
TIGER=$DATA/terrain_inputs/tl_2023_us_state/tl_2023_us_state.shp
LOG=logs/overnight
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5

status() { echo "$(date '+%F %T')  $*" | tee -a "$LOG/STATUS"; }
job() {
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

while pgrep -f "run_overnight.sh|run_newspecies.sh" > /dev/null; do sleep 60; done
status "followup queue started"
sleep 300

# 1. Metrics backfill (main runs; range-sensitivity runs were made with metrics already).
for f in results_new_*.txt; do
  case $f in *summary*|*_range*|*_ext*) continue ;; esac
  sp=${f#results_new_}; sp=${sp%.txt}
  grep -q AUC "$f" && continue
  job "metrics_$sp" 40m uv run python -u exp_bbs_newspecies.py "$DATA" "$DERIVED" "$BBS" "$sp"
  sleep 120
done
uv run python summarize_newspecies.py > /dev/null 2>&1 && status "summary: results_new_summary.txt (with metrics)"

# 2. Extended grid where the frozen network or habitat-amount pick is on the grid edge.
EDGE=$(grep -lE "frozen: network net (t2 d|t[0-9.]+ d22\.5)|habitat amount ha d22\.5" results_new_*.txt \
       | grep -vE "summary|_range|_ext" | sed -E 's/results_new_(.*)\.txt/\1/')
status "edge picks: $(echo $EDGE)"
for sp in $EDGE; do
  THETAS=0.25,0.5,1,2,4 DS=2.625,5.5,11.25,22.5,45 job "new_${sp}_ext" 60m \
    uv run python -u exp_bbs_newspecies.py "$DATA" "$DERIVED" "$BBS" "$sp"
  sleep 120
done
uv run python summarize_newspecies.py _ext > /dev/null 2>&1 && status "summary: results_new_summary_ext.txt"

# 3. Nonlinear settlement at lower s.
for sp in pilwoo stejay; do
  NL_S=0.005,0.01,0.02,0.05 job "nl_${sp}_lowS" 75m uv run python -u exp_nl_species.py "$DATA/US-Conform" "$DERIVED" "$BBS" "$TIGER" "$sp"
  sleep 600
done
status "followup queue finished"
