#!/bin/sh
# Re-export ecoflux picks from the wide-grid selection (bbs-layers/20261203-094309), the one the paper's fitted
# results use, for the 44 species whose pick changed; then viz_web.py rebuilds the browser layers.
cd ~/Projects/ecoflux-experiments
exec taskpolicy -b efx exp run viz-export --set methods=ecoflux --set c_run=/Users/eigensoup/Data/ecoflux-data/runs/bbs-layers/20261203-094309/out --set species=acafly,acowoo,bawwar,blujay,boboli,brespa,brnthr,carchi,cerwar,comyel,dickci,dowwoo,eawpew,fiespa,graspa,hamfly,herthr,hoowar,horlar,kenwar,larbun,louwat,pilwoo,prawar,pygnut,rebwoo,reevir,sagthr,savspa,scatan,spotow,stejay,swaspa,towwar,tuftit,veery,wesmea,westan,wewwar,whbnut,woothr,wrenti,yebcha,yetvir --note "ecoflux picks from wide-grid selection (20261203-094309); 44 changed species; old picks in derived/viz/_old-picks-narrow-grid-20261118"
