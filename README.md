# ecoflux-experiments

Numerical experiments for [ecoflux](https://github.com/eigensoup/ecoflux): validating the killed
electrical network against EcoScape, Omniscape, eBird and the Breeding Bird Survey, plus solver,
walker and theory checks. The proofs are in
[ecoflux-proofs](https://github.com/eigensoup/ecoflux-proofs), and the paper in
[ecoflux-paper](https://github.com/eigensoup/ecoflux-paper).

Experiments are run and inspected with the `efx` CLI (from ecoflux). Inputs come from
`efx data`, and every run is recorded in the data root, never in this checkout.

## Setup

```sh
uv sync                                   # Python environment (the ecoqs package + scripts)
efx config init                           # if you have no ~/.config/ecoflux/config.toml yet
# then set experiments_dir = "<this checkout>" in it (or export ECOFLUX_EXPERIMENTS)
efx data fetch --all                      # inputs; some datasets need manual steps (efx data list)
uv run pytest -q tests
```

## Baselines on this machine (EcoScape and Omniscape)

`speed-ecoscape` and `speed-omniscape` time the two published methods here, on the rasters and
settings of the EcoScape reproduction archive's own speed tests, for comparison with
`speed-published` (ecoflux). Each runs in its own environment, which `scripts/exp_speed_baselines.py`
launches:

```sh
brew install gdal juliaup && juliaup add 1.11 && juliaup default 1.11
envs/ecoscape/setup.sh                                   # EcoScape 0.2.3 venv + requirements.lock
julia --project=envs/omniscape -e 'using Pkg; Pkg.instantiate()'   # Omniscape 0.6.2, Manifest.toml
efx exp run speed-ecoscape --set device=mps,cpu         # 6 cases x 2 devices
efx exp run speed-omniscape --set threads=14            # 6 cases; the largest took ~1 h on 16 threads
efx exp run speed-omniscape --set cases=pilwoo:US-NC:21 # one case, as a smoke test
```

EcoScape follows `Notebooks/Analysis/Speed_test.ipynb` (n = (2d+1)^2/36 simulations, tiles of 500,
batches of 20); Omniscape follows `Notebooks/Omniscape/PrepareRuns.ipynb` (conductance =
`transmission.tif`, block size 3) and is timed after a warm-up on a crop, so Julia compilation is
excluded. Results go to `results_speed_<method>.tsv`, headed by the versions used.

## Running

```sh
efx exp list                                     # registered experiments and their parameters
efx exp run bbs-periods                          # detached; prints the run reference
efx exp run nl-species --set species=pilwoo --set s_values=0.005,0.01,0.02,0.05 --timeout 75m
efx exp run arm-b -n                             # dry run: the resolved command lines
efx exp run scripts/exp_moments.py -f            # ad hoc: any script, recorded the same way
efx exp runs                                     # all runs: state, step, duration, progress
efx exp show                                     # latest run: record, progress, newest outputs, log tail
efx exp show bbs-newspecies                      # latest run of an experiment
efx exp log -f bbs-newspecies/20261111-0921      # follow a log (Ctrl-C stops following only)
efx exp stop bbs-newspecies                      # SIGINT to the current step, SIGKILL after 60 s
efx exp verify <run>                             # outputs still match their recorded hashes
efx exp rerun <run>                              # same experiment, parameters and options
ls "$(efx exp path <run>)/out"
```

A run is a directory `$(efx exp path)/<experiment>/<YYYYMMDD-HHMMSS>/`:

| File | Content |
|---|---|
| `run.toml` | What ran: resolved command lines and environment per step, parameters, git commit and branch of this checkout, `uv.lock` hash, host, and the input datasets with their recorded checksums |
| `git.diff` | Uncommitted changes in this checkout when the run started (commit first for clean records) |
| `status.toml` | Live state, rewritten by the supervisor: step i/n, heartbeat, per-step outcome and exit code |
| `log.txt` | Everything the steps printed, with step headers |
| `progress` | `done total time message`, written by `ecoqs.out.progress()` |
| `out/` | The steps' working directory and `$ECOFLUX_OUT`: the results |
| `outputs.toml` | Size and SHA-256 of every file in `out/` at the end, for `efx exp verify` |

Runs are detached into their own session (on macOS under `caffeinate -i`), so they survive the
terminal closing. Steps run with `nice 15`, 4 BLAS threads and capped MPS memory (see
`[defaults]` in `experiments.toml`).

## Viewing maps

`efx-view` opens rasters from runs, the maps directory or anywhere in [GeoLibre](https://geolibre.app),
served from localhost (no Jupyter, no account):

```sh
uv run efx-view bbs-layers                        # latest run of an experiment: its out/ rasters
uv run efx-view speed-tiles --match 'metal_1e-6' --log
uv run efx-view m50.tif m50.distinct.tif          # files or directories
uv run efx-view --maps --match distinct           # the efx maps directory
```

Each raster is converted once (by `gdalwarp`) to a web-mercator COG in
`<data_root>/cache/view/`, keyed on path, modification time and options. Zeros are transparent
(`--keep-zeros` shows them), colours span the 2nd–98th percentile (`--range MIN MAX` to fix
them; on `--log` at most four decades), and one layer per raster is added with the first
visible. The command serves the files until Ctrl-C. GeoLibre comes from the `viz` dependency
group, installed by default; GDAL from Homebrew.

## Writing experiments

- Scripts live in `scripts/`, the shared code in `ecoqs/`.
- Write results with `from ecoqs.out import out_path` and `out_path("results_x.txt")`, not next
  to the script. Report progress in long loops with `ecoqs.out.progress(i, n, label)`.
- Scripts that only print their results get `stdout = "results_x.txt"` in the registry.
- Register the experiment in `experiments.toml`: input paths come from `[vars]` and
  `{data:<dataset>}` placeholders (recorded as inputs), parameters from `params` (overridable with
  `--set`), sweeps from `foreach`, follow-up steps from `[[experiment.then]]`.
- Caches shared between runs (state grids, arm tables) go in the `ecoscape-qs-derived` dataset
  (`{DERIVED}`), not in `out/`.

## Legacy

`legacy/results/` holds the result files and `legacy/logs/` the queue logs from before this
repository existed (when the scripts lived in `ecoscape-qs/numerics` and wrote next to
themselves). `legacy/runners/` holds the old queue scripts; their jobs are now registry entries.

## Pending runs

Done (2026-11-17/18, `queues/accuracy.sh`): `layers/20261117-203044` (50 species; stejay rebuilt in
`layers/20261118-034639` after a stale empty land cover), `bbs-newspecies` metrics backfill and
extended grid, `nl-species/20261118-021801` (low s: nonlinear = linear). `bbs-compare/20261117-161408`
re-records the legacy `results_compare_*` (identical summary).

Done: `bbs-layers/20261118-045443`, experiment C on all 50 species at 600 m (`--set coarsen=2`).
`ecoscape-paper-check/20261118-132811`: the paper's Cv4 configuration rerun on stejay WY, acowoo OR
and pilwoo VT matches the published rasters on habitat (Pearson 0.988-0.990, rel L1 0.016-0.049;
compared on the grid intersection, since the published rasters are trimmed 100 px, not 4d).

Running: `ecoscape-new`, EcoScape (paper configuration, rerun) vs the killed network on 10 species
x 3 states chosen by the fixed rule in `select_ecoscape_cases.py` (P0 detections only).

Done: `ecoscape-new/20261118-134206` (network >= EcoScape in 17/20 species-periods, never
significantly below) and `ecoscape-trunc/20261118-182745` (CG stopped at k = 80 is indistinguishable
on BBS; k = 40 keeps the comparison; k = 20 gives negative iterates).

Overnight 2026-11-18 (`queues/overnight.sh`, log `runs/overnight-20261118.log`):

* speed with fixed compute resources (quiet machine, normal priority, ecoflux Metal and EcoScape mps
  on the GPU, CPU methods at 10 threads = the P-cores): `speed-published` with an rtol sweep,
  `speed-tiles` (EcoScape paper configuration vs ecoflux on ecoscape-new tiles), `speed-ecoscape`,
  `speed-omniscape`, `speed-synthetic`;
* accuracy at nice 19: `pooled-layers`, `ecoscape-new` rerun with per-route tables then
  `pooled-ecoscape`, `ecoscape-rtol` (BBS at rtol 1e-3 to 1e-1), `ecoscape-seed` (EcoScape seed 2),
  each pooled; `bbs-layers` at 300 m for reevir, ovenbi, haiwoo, hoowar, bawwar.

### Needs fixing (found in the overnight runs, 2026-11-19)

* [ ] `exp_speed_baselines.py` `versions()`: `os.nice(0)` raises `PermissionError` (EPERM) under the
  runner, after each timing has finished, so `speed-ecoscape/20261118-211234` and
  `speed-omniscape/20261118-213535` are marked failed and wrote no table. The timings are in their
  `log.txt` (`ecoscape n=... seconds=...`, `omniscape threads=10 seconds=...`). Fix: use
  `os.getpriority(os.PRIO_PROCESS, 0)`, then rerun or parse the logs.
* [ ] Omniscape at the largest distance (acowoo d 90, pilwoo d 84, 10 threads) fails genuinely:
  Circuitscape's AMG-preconditioned CG leaves a relative residual above 1e-4 on some moving windows.
  Decide whether to report it as a failure of the baseline or retry with another Circuitscape solver.
* [ ] `bbs-layers` at 300 m (`coarsen=1`, grids of ~150M px): reevir, ovenbi, haiwoo and bawwar fail
  with MPS out of memory (10.66 GiB cap); only hoowar finished. Needs a CPU path, a tiled solve, or
  a raised watermark before the 300 m confirmation can be rerun.
* [ ] The runner reports a species that raised an exception inside `bbs-layers` as `succeeded`
  (`=== species=reevir succeeded` after `reevir: FAILED ...`). A failed species should fail its step.
* [ ] `speed-synthetic`: the CPU table stops after d 64 at 8192^2 and d 16 at 12288^2; check
  whether a cap or a crash cut it short.

To add for experiment C (framing: the paper's claim is speed at matched accuracy, so these test
parity, not superiority):

1. Cluster bootstrap intervals (1-degree cells, as in `bbs-compare`) for each species' gains, plus a
   pooled estimate across species, in a summary script that reads `bbs_cov_600m.csv` (no re-solves).
2. EcoScape as an arm on a subset of small-range species, giving a direct non-inferiority comparison
   of the network against EcoScape with the same inputs, with time to solution recorded as an outcome
   (accuracy runs stay at nice 19; speed is measured separately when the machine is quiet).
3. 300 m confirmation for the species with clear effects (reevir, ovenbi, haiwoo, hoowar, bawwar).
4. A wider grid (theta > 4, d > 45) where picks land on the edge.
5. Investigate why scatan differs between `bbs-newspecies` (forest land cover, eastern region) and
   `bbs-layers` (own range and habitat).

Not queued: acowoo nonlinear (d = 180, q ~ 5e-5: CG did not finish the first state in 14 min; it
needs a looser tail tolerance or a different solver), and the absolute metrics in
`exp_bbs_periods.py` and the continental experiments.
