#!/usr/bin/env bash
# Accuracy queue (no speed tests): one job at a time, background QoS, nice 19.
#
#   taskpolicy -b queues/accuracy.sh            # from the checkout; detaches each run via efx exp
#   efx exp runs                                 # progress
#
# Order: layers for species/species.csv (inputs for the 50-species accuracy experiment) ->
# B1 metrics backfill -> B2 extended grid for edge picks -> B3 nonlinear settlement at low s.
# A (bbs-compare re-record) is done: bbs-compare/20261117-161408, identical to legacy.
# Layers already built are reused; the first species without land cover triggers the one-time
# contiguous-US warp (~30-40 min at full speed; longer at this priority).
set -u
cd "$(dirname "$0")/.."
wait_run() {
    local R; R=$(ls -d "$(efx exp path)/$1"/* | tail -1)
    until grep -q 'state = "\(succeeded\|failed\|stopped\)"' "$R/status.toml"; do sleep 60; done
    echo "$1: $(grep '^state' "$R/status.toml") $R"
}
run() { local name=$1; shift; taskpolicy -b efx exp run "$name" --nice 19 "$@" | grep started; wait_run "$name"; sleep 120; }

run layers --note "50 species; land cover warped once for the US and cropped per species"
run bbs-newspecies --set species=carchi,pilwoo,rebwoo,reevir,scatan,tuftit,wewwar,whbnut,woothr --note "metrics backfill"
run bbs-newspecies --set species=btnwar,grcfly,cerwar,hoowar,haiwoo,ovenbi,scatan,reevir,rebwoo,whbnut,wewwar,veery,woothr \
    --set thetas=0.25,0.5,1,2,4 --set ds=2.625,5.5,11.25,22.5,45 --timeout 3h --note "extended grid for edge picks"
run nl-species --set species=pilwoo,stejay --set s_values=0.005,0.01,0.02,0.05 --timeout 3h --note "low s"
