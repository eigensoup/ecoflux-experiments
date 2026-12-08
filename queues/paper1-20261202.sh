#!/usr/bin/env bash
# Queue for paper 1 (the killed network), chained after queues/tonight-20261202.sh: it waits for that
# queue's "queue done", then reruns the legacy experiments (e2, e4-certified, omniscape) as recorded
# runs, measures iterations against open-terrain geometry, adds per-species intervals, and sweeps theta
# on the EcoScape state tiles. One job at a time, nice 19, background QoS, 4 threads.
# Expected total after the first queue: about 3-5 hours. Start with:
#
#   nohup caffeinate -is queues/paper1-20261202.sh > ~/Data/ecoflux-data/runs/paper1-20261202.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)

wait_run() {
    local R; R=$(ls -d "$RUNS/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$(date '+%F %T') $1: $(grep '^state' "$R/status.toml") $R"
}
acc() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 60; }
latest() { ls -d "$RUNS/$1"/* | tail -1; }

until grep -q "queue done" "$RUNS/tonight-20261202.log" 2>/dev/null; do sleep 300; done
echo "$(date '+%F %T') queue start (after tonight-20261202); $(ecoflux --version); $(git rev-parse --short HEAD)"
acc e2 --note "legacy rerun: walkers vs CG at equal accuracy (paper sec:exp-walkers)"
acc e4-certified --note "legacy rerun: certificate, mixed precision, multi-shift, tiles on pilwoo NC (paper sec:exp-certified)"
acc omniscape --note "legacy rerun: exact and sampled cumulative current vs killed current (paper sec:exp-omniscape)"
acc iterations-geometry --note "iterations vs bound and open-terrain geometry, 50 species x default/pick"
acc pooled-layers --note "rerun with per-species intervals (network vs habitat fraction)"
acc pooled-ecoscape --set run_out="$(latest ecoscape-new)/out" --note "rerun with per-species intervals (network default vs EcoScape)"
acc ecoscape-theta --note "theta sweep 0.25..32 on the 10 x 3 state tiles"
acc pooled-ecoscape --set run_out="$(latest ecoscape-theta)/out" --note "pooled theta sweep vs EcoScape"
echo "$(date '+%F %T') queue done"
