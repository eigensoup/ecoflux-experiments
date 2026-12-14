#!/bin/sh
# EcoScape only, all species (existing rasters are skipped). Background QoS. Omniscape deferred to later nights.
cd ~/Projects/ecoflux-experiments
exec taskpolicy -b efx exp run viz-export --set methods=ecoscape --set species=acowoo,pilwoo,stejay,acafly,bawwar,blujay,btnwar,carchi,cerwar,dowwoo,eawpew,grcfly,haiwoo,hoowar,kenwar,louwat,ovenbi,rebwoo,reevir,scatan,tuftit,veery,wewwar,whbnut,woothr,yetvir,boboli,dickci,easmea,graspa,horlar,larbun,savspa,wesmea,brespa,brnthr,fiespa,prawar,sagthr,spotow,wrenti,yebcha,hamfly,herthr,mouchi,pygnut,towwar,westan,comyel,swaspa --note "ecoscape only, all 50 species, existing skipped; per-species lock"
