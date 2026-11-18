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

`queues/accuracy.sh` runs the pending accuracy work one job at a time at background priority
(`taskpolicy -b queues/accuracy.sh`; progress with `efx exp runs`):

1. `layers`: EcoScape-style inputs for the 50 species in `species/species.csv` (see
   `envs/ecoscape/make_layers.py`). Needs the IUCN Red List token and eBird Status & Trends key in
   the macOS Keychain (`security add-generic-password -a "$USER" -s iucn-redlist-api -w`, and
   `-s ebird-st`). Built so far: acowoo, stejay (land cover only), pilwoo.
2. `bbs-newspecies` metrics backfill (D2, rho, AUC) for 9 species.
3. `bbs-newspecies` extended (theta, d) grid for the 13 species whose frozen pick was on the grid edge.
4. `nl-species` nonlinear settlement at low s for pilwoo and stejay.

Done: `bbs-compare/20261117-161408` re-records the legacy `results_compare_*` (identical summary).

Next to build: the 50-species accuracy experiment (killed network vs habitat amount vs EcoScape on
the new layers, selected on BBS 2000-2011 and scored on 2012-2018 and 2019-2025, as in
`exp_bbs_newspecies.py`), tested first on Wrentit.

Not queued: acowoo nonlinear (d = 180, q ~ 5e-5: CG did not finish the first state in 14 min; it
needs a looser tail tolerance or a different solver), and the absolute metrics in
`exp_bbs_periods.py` and the continental experiments.
