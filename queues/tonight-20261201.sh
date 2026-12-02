#!/usr/bin/env bash
# Queue for the night of 2026-12-01: distinct visitors and step weighting on synthetic rasters.
# Not started automatically. Start with:
#
#   nohup caffeinate -is queues/tonight-20261201.sh > ~/Data/ecoflux-data/runs/tonight-20261201.log 2>&1 &
#
# All runs are CPU-only (scipy sparse LU and sweeps, plus `ecoflux solve --backend cpu`), one at a
# time, nice 19 and background QoS. Expected total: about 2-3 hours.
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
acc draft-check --note "E3: draft approximations vs exact, mixture quadrature, CLI --distinct check"
acc patches --note "E1: isolated patches 1..64, d 10/20/50, three matrix levels per model"
acc two-patches --note "E2: two patches across gaps 1..64, S_ext"
echo "$(date '+%F %T') queue done"
