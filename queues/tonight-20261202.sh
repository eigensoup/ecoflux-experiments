#!/usr/bin/env bash
# Queue for the night of 2026-12-02: distinct visitors and power-law visits on the 50 BBS species.
# Not started automatically. Start with:
#
#   nohup caffeinate -is queues/tonight-20261202.sh > ~/Data/ecoflux-data/runs/tonight-20261202.log 2>&1 &
#
# One run, 50 species in sequence (EcoScape species first): GPU visit solves plus CPU tiled
# self-visits on the route discs (4 threads); nice 19 and background QoS. Expected total: about 5-8 hours.
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)

wait_run() {
    local R; R=$(ls -d "$RUNS/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$(date '+%F %T') $1: $(grep '^state' "$R/status.toml") $R"
}
acc() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 60; }

echo "$(date '+%F %T') queue start; $(ecoflux --version); $(git rev-parse --short HEAD)"
acc bbs-distinct --note "S and power-law visits at the C run's frozen picks, 50 species, BBS P1/P2"
echo "$(date '+%F %T') queue done"
