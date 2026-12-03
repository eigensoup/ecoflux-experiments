#!/usr/bin/env bash
# Reruns of the three overnight failures (2026-12-03).
# omniscape and pooled-ecoscape are light and run now, beside the wide grid;
# speed-ecoscape is a timing run, so it waits for the overnight queue to finish.
cd "$(dirname "$0")/.."
log=~/Data/ecoflux-data/runs/fixes-20261203.log
say() { echo "$(date '+%F %T') $*" >> "$log"; }
say "start"
efx exp run omniscape --nice 19 --note "rerun after out_path shadowing fix" >> "$log" 2>&1
efx exp run pooled-ecoscape --nice 19 --set run_out=$HOME/Data/ecoflux-data/runs/ecoscape-theta/20261203-004102/out \
  --note "pooled theta sweep vs EcoScape; rerun after arm-name fix" >> "$log" 2>&1
say "waiting for the overnight queue (pid 50586)"
while kill -0 50586 2>/dev/null; do sleep 60; done
efx exp run speed-ecoscape --note "fixed resources: quiet machine, mps; rerun after rebuilding envs/ecoscape (arm64 python)" >> "$log" 2>&1
say "done"
