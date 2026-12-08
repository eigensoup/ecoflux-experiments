#!/usr/bin/env bash
# Second queue for paper 1, chained after queues/paper1-20261202.sh (waits for its "queue done"):
#
# Order: speed runs first (they need the quiet night hours), then 300 m, then the wider grid.
#
# 1. 300 m confirmation of experiment C on the five species with clear network effects, solved with the
#    ecoflux CLI (the PyTorch MPS solver ran out of GPU memory on these 152M-pixel grids). nice 19,
#    background QoS, 4 threads. About 1 h per species.
# 2. Speed bookkeeping, at full speed on a quiet machine (no taskpolicy, the registry's nice 15, 10
#    threads, as in the runs they replace), not before 00:30: EcoScape and Omniscape timed again now that
#    the os.nice crash is fixed, Omniscape's two failing cases again with Circuitscape's cholmod solver,
#    and the synthetic scaling table on the full CPU grid. About 2 h.
# 3. The wider parameter grid at 600 m for all 50 species: theta 0.0625..16 and d up to 90, reusing every
#    candidate already solved in experiment C (bbs_cov_600m.csv). nice 19, background QoS. About 10 h.
#
#   nohup caffeinate -is queues/paper1b-20261202.sh > ~/Data/ecoflux-data/runs/paper1b-20261202.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)
SPECIES=acowoo,pilwoo,stejay,acafly,bawwar,blujay,btnwar,carchi,cerwar,dowwoo,eawpew,grcfly,haiwoo,hoowar,kenwar,louwat,ovenbi,rebwoo,reevir,scatan,tuftit,veery,wewwar,whbnut,woothr,yetvir,boboli,dickci,easmea,graspa,horlar,larbun,savspa,wesmea,brespa,brnthr,fiespa,prawar,sagthr,spotow,wrenti,yebcha,hamfly,herthr,mouchi,pygnut,towwar,westan,comyel,swaspa

wait_run() {
    local R; R=$(ls -d "$RUNS/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$(date '+%F %T') $1: $(grep '^state' "$R/status.toml") $R"
}
acc() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 60; }
latest() { ls -d "$RUNS/$1"/* | tail -1; }
fast() { local name=$1; shift; efx exp run "$name" "$@" | grep started; wait_run "$name"; sleep 120; }

until grep -q "queue done" "$RUNS/paper1-20261202.log" 2>/dev/null; do sleep 300; done
echo "$(date '+%F %T') queue start (after paper1-20261202); $(ecoflux --version); $(git rev-parse --short HEAD)"

until [ "$(date +%H%M)" -ge 0030 ] && [ "$(date +%H)" -lt 12 ]; do sleep 300; done
echo "$(date '+%F %T') speed runs start; load $(sysctl -n vm.loadavg)"
fast speed-ecoscape --note "fixed resources: quiet machine, mps; rerun after the os.nice fix"
fast speed-omniscape --set threads=10 --note "fixed resources: quiet machine, 10 threads (P-cores); cg+amg as published; rerun after the os.nice fix"
fast speed-omniscape --set threads=10 --set solver=cholmod --set cases=acowoo:US-CA:90,pilwoo:US-NC:84 \
    --note "fixed resources: quiet machine, 10 threads; cholmod for the two cases where cg+amg fails"
fast speed-synthetic --note "fixed resources: quiet machine, 10 threads; full CPU grid"

acc bbs-layers --set species=reevir,ovenbi,haiwoo,hoowar,bawwar --set coarsen=1 --set solver=cli --timeout 4h \
    --note "300 m confirmation of experiment C via the ecoflux CLI (replaces 20261119-020540, MPS out of memory)"
acc pooled-layers --set c_run="$(latest bbs-layers)/out" --set suffix= --note "pooled 300 m confirmation (5 species)"

acc bbs-layers --set species=$SPECIES --set coarsen=2 --set thetas=0.0625,0.125,0.25,0.5,1,2,4,8,16 \
    --set ds=2.625,5.5,11.25,22.5,45,64,90 --set tag=wide --set reuse=_600m \
    --note "wider grid at 600 m (theta 0.0625-16, d to 90), reusing experiment C's candidates"
acc pooled-layers --set c_run="$(latest bbs-layers)/out" --set suffix=_600m_wide --note "pooled wider grid (50 species)"
echo "$(date '+%F %T') queue done"
