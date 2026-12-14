#!/bin/sh
# Resume viz-export baselines (EcoScape + Omniscape) for the 26 species not yet done; start at 23:00 on 2026-12-09.
cd ~/Projects/ecoflux-experiments
while [ "$(date +%Y%m%d%H%M)" -lt 202612092300 ]; do sleep 30; done
exec taskpolicy -b efx exp run viz-export --set methods=ecoscape,omniscape --set threads=2 --set species=eawpew,boboli,veery,spotow,btnwar,easmea,grcfly,ovenbi,brnthr,wesmea,bawwar,rebwoo,stejay,blujay,yebcha,herthr,pilwoo,acowoo,whbnut,graspa,reevir,dowwoo,comyel,haiwoo,horlar,savspa --note "resume 2: remaining 26 species (eawpew onward), baselines only, background QoS, 2 Omniscape threads"
