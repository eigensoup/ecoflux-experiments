# ecoflux-experiments

Numerical experiments for [ecoflux](https://github.com/eigensoup/ecoflux): validating the killed
electrical network against EcoScape, Omniscape, eBird and the Breeding Bird Survey, plus solver,
walker and theory checks. The proofs are in
[ecoflux-proofs](https://github.com/eigensoup/ecoflux-proofs). The LaTeX note that reports these
results is in `~/Academics/ecoscape-qs/tex`.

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
The note cites the legacy files by name.

## Pending runs

The follow-up queue deferred on 2026-11-10 (`legacy/runners/run_followup.sh`), as `efx exp` runs.
Each run writes into its own `out/`, so the old "skip species that already have metrics" logic no
longer applies: name the species explicitly.

```sh
# 1. Metrics backfill (D2, rho, AUC) for species whose legacy results lack them (~40 min).
efx exp run bbs-newspecies --set species=carchi,pilwoo,rebwoo,reevir,scatan,tuftit,wewwar,whbnut,woothr \
    --note "metrics backfill"
# 2. Extended grid for species whose frozen pick was on the grid edge (~1-2 h); pick the species
#    from the legacy results (grep -lE "frozen: network net (t2 d|t[0-9.]+ d22\.5)|habitat amount ha d22\.5" legacy/results/results_new_*.txt).
efx exp run bbs-newspecies --set species=<edge species> --set thetas=0.25,0.5,1,2,4 \
    --set ds=2.625,5.5,11.25,22.5,45 --note "extended grid"
# 3. Nonlinear settlement at low s (up to 2.5 h).
efx exp run nl-species --set species=pilwoo,stejay --set s_values=0.005,0.01,0.02,0.05 --timeout 75m
```

Not queued: acowoo nonlinear (d = 180, q ≈ 5e-5: CG did not finish the first state in 14 min; it
needs a looser tail tolerance or a different solver), and the absolute metrics in
`exp_bbs_periods.py` and the continental experiments.
