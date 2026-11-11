"""Honest selection of the killed-network configuration, and a regional arm.

``exp_ab_nested.py`` picks the configuration (theta, dispersal scale, visits or current) with the
highest *training* log-likelihood inside each outer fold. For Steller's Jay that choice flips
between distant configurations depending on which region is held out (``diag_stejay.py``).
This script compares, inside the same outer folds:

- ``B default``: theta = 1, published radius, log visits (no selection).
- ``B* train-lik``: the old rule, highest training log-likelihood.
- ``B* inner-CV``: highest held-out log-likelihood over inner spatial-block folds of the
  outer training cells.
- ``B default, regional slopes``: default covariate with a separate intercept and slope per
  region (the reference for the next arm).
- ``B regional inner-CV``: each region picks its own configuration by inner CV on that
  region's training cells. Same design as the previous arm, so any gain over it comes from
  regional selection.

Regions are fixed in advance by state, not tuned: Pacific Northwest (WA, OR), rest of the
West, and East. A region with fewer than ``MIN_REGION`` cells is merged into the West.

With ``coast`` as the fourth argument the West is split instead into Pacific coast (WA, OR, CA)
and interior. That split was chosen *after* seeing that California drives the leave-one-state-out
loss of the default regions for Steller's Jay, so treat its results as exploratory.

Usage: ``uv run python -u exp_ab_select.py <US-Conform root> <derived dir> [species,...] [coast]``
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, fit_nb, load_species, nb_loglik
from exp_ab_nested import DISPERSAL, OUTPUTS, logged, stem

THETAS = (0.25, 0.5, 1.0, 2.0, 4.0)
SCALES = (0.25, 0.5, 1.0, 2.0)
INNER = 5
MIN_REGION = 200
PNW = {"US-WA", "US-OR"}
WEST = {"US-AZ", "US-CA", "US-CO", "US-ID", "US-MT", "US-NM", "US-NV", "US-UT", "US-WY"}


def regions_of(states: np.ndarray, coast: bool = False) -> np.ndarray:
    """Region label per cell, merging small regions into the West."""
    first = PNW | {"US-CA"} if coast else PNW
    reg = np.where(np.isin(states, list(first)), "PNW", np.where(np.isin(states, list(WEST)), "West", "East"))
    for r in ("PNW", "East"):
        if 0 < (reg == r).sum() < MIN_REGION:
            reg[reg == r] = "West"
    return reg


def score(effort, y, x, train, test) -> tuple[float, float]:
    """Held-out and training NB log-likelihood for ``effort`` plus columns ``x``."""
    x_all = effort if x is None else np.hstack([effort, x])
    mean, sd = x_all[train].mean(0), x_all[train].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    design = np.hstack([np.ones((len(x_all), 1)), (x_all - mean) / sd])
    fit = fit_nb(design[train], y[train])
    params = np.concatenate([fit.coef, [np.log(fit.alpha)]])
    return nb_loglik(params, design[test], y[test]), fit.loglik


def regional_design(x: np.ndarray, reg: np.ndarray, names: list[str]) -> np.ndarray:
    """Region dummies (all but the first) and one slope column per region."""
    dummies = [(reg == r).astype(float) for r in names[1:]]
    slopes = [np.where(reg == r, x, 0.0) for r in names]
    return np.column_stack(dummies + slopes)


def inner_pick(effort, y, cols, idx, lat, lng) -> int:
    """Index of the candidate with the best inner spatial-block CV score on cells ``idx``."""
    blocks = [f"{np.floor(a)}:{np.floor(b)}" for a, b in zip(lat[idx], lng[idx])]
    unique = sorted(set(blocks))
    order = np.random.default_rng(1).permutation(len(unique))
    fold_of = {b: int(order[i] % INNER) for i, b in enumerate(unique)}
    lab = np.array([fold_of[b] for b in blocks])
    e, yy = effort[idx], y[idx]
    totals = np.zeros(len(cols))
    for f in np.unique(lab):
        te = lab == f
        for k, c in enumerate(cols):
            totals[k] += score(e, yy, c[idx][:, None], ~te, te)[0]
    return int(totals.argmax())


def outer_fold(fold, labels, effort, y, cols, default, reg, lat, lng):
    """All arms' held-out scores and picks for one outer fold."""
    test = labels == fold
    train = ~test
    out, picks = {}, {}
    out["B default"] = score(effort, y, default[:, None], train, test)[0]
    trains = [score(effort, y, c[:, None], train, test) for c in cols]
    k = int(np.argmax([t[1] for t in trains]))
    out["B* train-lik"], picks["train-lik"] = trains[k][0], k
    k = inner_pick(effort, y, cols, np.flatnonzero(train), lat, lng)
    out["B* inner-CV"], picks["inner-CV"] = trains[k][0], k
    names = sorted(set(reg[train]))
    out["B default, regional slopes"] = score(effort, y, regional_design(default, reg, names), train, test)[0]
    chosen = np.zeros(len(y))
    for r in names:
        idx = np.flatnonzero(train & (reg == r))
        k = inner_pick(effort, y, cols, idx, lat, lng)
        picks[f"region {r}"] = k
        chosen = np.where(reg == r, cols[k], chosen)
    out["B regional inner-CV"] = score(effort, y, regional_design(chosen, reg, names), train, test)[0]
    return out, picks


def main() -> None:
    """Print outer-fold held-out gains of every arm, for spatial blocks and states."""
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    species_list = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "all" else SPECIES
    coast = len(sys.argv) > 4 and sys.argv[4] == "coast"
    first = "Pacific coast (WA, OR, CA)" if coast else "PNW (WA, OR)"
    print(f"# grid: theta {THETAS}, scale {SCALES}; inner folds {INNER}; regions {first} / West / East")
    for species in species_list:
        configs = [(t, DISPERSAL[species] * s) for t in THETAS for s in SCALES]
        cells = load_species(root, species, derived=derived,
                             arm_b_files=tuple(stem(t, d) + ".csv" for t, d in configs))
        cov = cells.covariates
        names = [f"t{t:g} d{d:g} {o}" for t, d in configs for o in OUTPUTS]
        cols = [logged(cov[f"{stem(t, d)}:{o}"]) for t, d in configs for o in OUTPUTS]
        default = logged(cov[f"{stem(1.0, DISPERSAL[species])}:visits"])
        ecolog = logged(cov["ecoscape"])
        reg = regions_of(np.array(cells.state), coast)
        counts = {r: int((reg == r).sum()) for r in sorted(set(reg))}
        print(f"{species}: n={len(cells.counts)} cells, {len(cols)} candidates, regions {counts}", flush=True)
        for scheme, labels in {"spatial blocks": block_folds(cells),
                               "states": np.array(cells.state)}.items():
            folds = list(np.unique(labels))
            ref = np.array([score(cells.effort, cells.counts, ecolog[:, None], labels != f, labels == f)[0]
                            for f in folds])
            job = partial(outer_fold, labels=labels, effort=cells.effort, y=cells.counts, cols=cols,
                          default=default, reg=reg, lat=cells.lat, lng=cells.lng)
            with ProcessPoolExecutor() as pool:
                results = list(pool.map(job, folds))
            print(f"  [{scheme}, {len(folds)} folds; gains vs A_ecoscape (log)]")
            arms = results[0][0].keys()
            for arm in sorted(arms, key=lambda a: -sum(r[0][a] for r in results)):
                s = np.array([r[0][arm] for r in results])
                print(f"    {arm:28s} vs A(log): {s.sum() - ref.sum():+8.1f}  folds beating A(log): {int((s > ref).sum())}/{len(s)}")
            for key in results[0][1]:
                ks = [r[1][key] for r in results if key in r[1]]
                common = max(set(ks), key=ks.count)
                print(f"    picks {key:14s} most common '{names[common]}' ({ks.count(common)}/{len(ks)})")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
