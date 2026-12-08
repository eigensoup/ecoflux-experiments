#!/usr/bin/env bash
# Overnight queue, 2026-11-18: speed with fixed resources first, then accuracy at low impact.
#
#   nohup caffeinate -is queues/overnight.sh > ~/Data/ecoflux-data/runs/overnight-20261118.log 2>&1 &
#
# Phase S (speed): the machine to itself, normal priority, one run at a time. Fixed resources:
# GPU methods on the GPU (ecoflux Metal, EcoScape mps); CPU methods on the 10 performance cores
# (RAYON_NUM_THREADS = 10, Julia -t 10). Before each run: wait for the 1-minute load average to drop
# below 2.5 (at most 30 min) and log load, thermal and power state.
# Phase A (accuracy): nice 19 and background QoS, one run at a time.
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)

wait_run() {
    local R; R=$(ls -d "$RUNS/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$(date '+%F %T') $1: $(grep '^state' "$R/status.toml") $R"
    LAST=$R
}
quiet() {
    for _ in $(seq 30); do
        awk -v l="$(sysctl -n vm.loadavg | awk '{print $2}')" 'BEGIN{exit !(l < 2.5)}' && break
        sleep 60
    done
    echo "$(date '+%F %T') machine: $(uptime | sed 's/.*load/load/'); $(pmset -g therm | grep -i -E 'CPU_Speed_Limit|thermal' | tr -s ' ' | tr '\n' ';'); $(pmset -g batt | head -1)"
}
speed() { local name=$1; shift; quiet; efx exp run "$name" "$@" | grep started; wait_run "$name"; sleep 120; }
acc() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 60; }

echo "$(date '+%F %T') overnight queue start; $(ecoflux --version); $(sysctl -n machdep.cpu.brand_string)"

# --- Phase S: speed (fixed compute resources) ---
speed speed-published --set rtols=1e-6,1e-4,1e-3,1e-2 --set threads=10 --set repeats=5 \
    --note "fixed resources: quiet machine, Metal + 10 P-core threads, rtol sweep"
speed speed-tiles --set threads=10 --set repeats=5 \
    --note "fixed resources: EcoScape paper config vs ecoflux on ecoscape-new tiles, rtol sweep"
speed speed-ecoscape --note "fixed resources: quiet machine, mps"
speed speed-omniscape --set threads=10 --note "fixed resources: quiet machine, 10 threads (P-cores)"
speed speed-synthetic --set threads=10 --note "fixed resources: scaling figure, 10 CPU threads"

# --- Phase A: accuracy (low impact) ---
acc pooled-layers --note "experiment C pooled across 50 species and per group"
acc ecoscape-new --set "case=blujay:PA+NY+WI,reevir:PA+NY+WI,westan:CA+OR+WA,herthr:NY+ME+CA,easmea:TX+IL+PA,wesmea:CO+CA+WY,spotow:CA+OR+WA,fiespa:PA+IL+NY,pilwoo:PA+NY+AL,stejay:CA+OR+WA" \
    --note "rerun with per-route tables for pooling (EcoScape rasters reused)"
acc pooled-ecoscape --set "run_out=$LAST/out" --note "pooled network vs EcoScape, 10 species"
acc ecoscape-rtol --note "BBS accuracy at CG rtol 1e-3, 1e-2, 3e-2, 1e-1"
acc pooled-ecoscape --set "run_out=$LAST/out" --note "pooled, rtol arms"
acc ecoscape-seed --note "EcoScape seed 2 on the 5 species with significant leads"
acc pooled-ecoscape --set "run_out=$LAST/out" --note "pooled, EcoScape seed 2"
acc bbs-layers --set species=reevir,ovenbi,haiwoo,hoowar,bawwar --set coarsen=1 --timeout 6h \
    --note "300 m confirmation of experiment C (600 m) for the species with clear effects"

echo "$(date '+%F %T') overnight queue done"
