#!/usr/bin/env bash
# 2026-12-03: the wide grid was stopped after 5 of 50 species (bbs-layers/20261203-074610) to time EcoScape
# on a quiet machine. Then the grid resumes with the remaining 45 species; before pooling, the 5 finished
# species' results are copied into the new run's out/ so the pool covers all 50.
#
#   nohup caffeinate -is queues/speed-then-wide-20261203.sh > ~/Data/ecoflux-data/runs/speed-then-wide-20261203.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
RUNS=$(efx exp path)
FIRST=$RUNS/bbs-layers/20261203-074610
DONE=acowoo,pilwoo,stejay,acafly,bawwar
REST=blujay,btnwar,carchi,cerwar,dowwoo,eawpew,grcfly,haiwoo,hoowar,kenwar,louwat,ovenbi,rebwoo,reevir,scatan,tuftit,veery,wewwar,whbnut,woothr,yetvir,boboli,dickci,easmea,graspa,horlar,larbun,savspa,wesmea,brespa,brnthr,fiespa,prawar,sagthr,spotow,wrenti,yebcha,hamfly,herthr,mouchi,pygnut,towwar,westan,comyel,swaspa

wait_run() {
    local R; R=$(/bin/ls -d "$RUNS/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$(date '+%F %T') $1: $(grep '^state' "$R/status.toml") $R"
}
acc() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 60; }
latest() { /bin/ls -d "$RUNS/$1"/* | tail -1; }
fast() { local name=$1; shift; efx exp run "$name" "$@" | grep started; wait_run "$name"; sleep 120; }

echo "$(date '+%F %T') queue start; load $(sysctl -n vm.loadavg)"
fast speed-ecoscape --note "fixed resources: quiet machine, mps; rerun after rebuilding envs/ecoscape (arm64 python)"

acc bbs-layers --set species=$REST --set coarsen=2 --set thetas=0.0625,0.125,0.25,0.5,1,2,4,8,16 \
    --set ds=2.625,5.5,11.25,22.5,45,64,90 --set tag=wide --set reuse=_600m \
    --note "wider grid at 600 m, remaining 45 species (first 5 in bbs-layers/20261203-074610)"
NEW=$(latest bbs-layers)
for sp in ${DONE//,/ }; do cp -n "$FIRST/out/results_layers_${sp}_600m_wide.txt" "$NEW/out/"; done
acc pooled-layers --set c_run="$NEW/out" --set suffix=_600m_wide --note "pooled wider grid (50 species; 5 copied from $FIRST)"
echo "$(date '+%F %T') queue done"
