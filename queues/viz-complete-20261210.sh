#!/bin/sh
# Finish viz-export baselines (EcoScape + Omniscape) for the 25 species still missing them. Per-species lock in
# exp_viz_export.py prevents overlapping runs. Background QoS, 2 Omniscape threads (as the 12-09 resume).
cd ~/Projects/ecoflux-experiments
exec taskpolicy -b efx exp run viz-export --set methods=ecoscape,omniscape --set threads=2 --set species=boboli,veery,spotow,btnwar,easmea,grcfly,ovenbi,brnthr,wesmea,bawwar,rebwoo,stejay,blujay,yebcha,herthr,pilwoo,acowoo,whbnut,graspa,reevir,dowwoo,comyel,haiwoo,horlar,savspa --note "complete baselines, 25 species; per-species lock fix; boboli ecoscape regenerated"
