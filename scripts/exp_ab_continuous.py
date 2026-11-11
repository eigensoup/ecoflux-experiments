"""Continuous (theta, d) selection of the killed network, by a smoothed inner-CV surface.

``exp_ab_select.py`` chose among 40 grid configurations by inner spatial-block CV, and the
woodpeckers' picks lay on the edge of the grid (acowoo theta 0.25 at 2d, pilwoo theta 2 at
d/4). This script

1. uses every (theta, d) table present for all states of a species, after the grid was
   extended past those edges (``run_grid_extension.sh``);
2. inside each outer fold, scores every candidate by inner 5-fold spatial-block CV on the
   training cells (as ``exp_ab_select.py``);
3. selects either the raw inner-CV argmax, or the grid point with the highest value of a
   quadratic surface in ``(log2 theta, log2 d)`` fitted to the inner-CV scores (one surface per
   output, visits or current). The surface regularizes the choice: it uses all candidates'
   scores instead of the noisiest single one;
4. on all cells, reports the continuous maximizer of the fitted surface and whether it lies
   inside the grid.

Usage: ``uv run python -u exp_ab_continuous.py <US-Conform root> <derived dir> [species,...]``
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, load_species
from exp_ab_nested import DISPERSAL, OUTPUTS, logged, stem
from exp_ab_select import INNER, score

PATTERN = re.compile(r"arm_b_(?:t([0-9.]+)_)?d([0-9.]+)\.csv$")


def available_configs(derived: Path, species: str) -> list[tuple[float, float]]:
    """(theta, d) pairs whose arm B table exists for every state of ``species``."""
    sets = []
    for state in sorted((derived / species).glob("US-*")):
        found = set()
        for f in state.glob("arm_b_*.csv"):
            m = PATTERN.match(f.name)
            if m and float(m.group(1) or 1.0) > 0:  # theta = 0 is the habitat-amount control
                found.add((float(m.group(1) or 1.0), float(m.group(2))))
        sets.append(found)
    return sorted(set.intersection(*sets))


def inner_scores(effort, y, cols, idx, lat, lng) -> np.ndarray:
    """Inner spatial-block CV held-out log-likelihood of every candidate on cells ``idx``."""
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
    return totals


def quad_features(lt: np.ndarray, ld: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones_like(lt), lt, ld, lt**2, ld**2, lt * ld])


def surface(lt, ld, out_idx, scores) -> list[np.ndarray]:
    """Least-squares quadratic coefficients per output."""
    coefs = []
    for o in range(len(OUTPUTS)):
        sel = out_idx == o
        coefs.append(np.linalg.lstsq(quad_features(lt[sel], ld[sel]), scores[sel], rcond=None)[0])
    return coefs


def smoothed_pick(lt, ld, out_idx, scores) -> int:
    coefs = surface(lt, ld, out_idx, scores)
    fitted = np.array([quad_features(lt[i : i + 1], ld[i : i + 1])[0] @ coefs[out_idx[i]]
                       for i in range(len(lt))])
    return int(fitted.argmax())


def continuous_max(coef, box) -> tuple[float, float, float, bool]:
    """Maximizer of a quadratic over a fine grid on ``box``; flags a stationary interior max."""
    (t0, t1), (d0, d1) = box
    tt, dd = np.meshgrid(np.linspace(t0 - 1, t1 + 1, 161), np.linspace(d0 - 1, d1 + 1, 161))
    vals = quad_features(tt.ravel(), dd.ravel()) @ coef
    k = int(vals.argmax())
    hess = np.array([[2 * coef[3], coef[5]], [coef[5], 2 * coef[4]]])
    concave = bool(np.all(np.linalg.eigvalsh(hess) < 0))
    t, d = tt.ravel()[k], dd.ravel()[k]
    inside = concave and t0 <= t <= t1 and d0 <= d <= d1
    return float(t), float(d), float(vals[k]), inside


def outer_fold(fold, labels, effort, y, cols, default, lt, ld, out_idx, lat, lng):
    test = labels == fold
    train = ~test
    held = [score(effort, y, c[:, None], train, test)[0] for c in cols]
    inner = inner_scores(effort, y, cols, np.flatnonzero(train), lat, lng)
    k_raw = int(inner.argmax())
    k_smooth = smoothed_pick(lt, ld, out_idx, inner)
    out = {"B default": score(effort, y, default[:, None], train, test)[0],
           "B* inner-CV (raw)": held[k_raw],
           "B* inner-CV (smoothed)": held[k_smooth]}
    return out, {"raw": k_raw, "smoothed": k_smooth}


def main() -> None:
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    species_list = sys.argv[3].split(",") if len(sys.argv) > 3 else SPECIES
    for species in species_list:
        configs = available_configs(derived, species)
        base = DISPERSAL[species]
        cells = load_species(root, species, derived=derived,
                             arm_b_files=tuple(stem(t, d) + ".csv" for t, d in configs))
        cov = cells.covariates
        cand = [(t, d, o) for t, d in configs for o in range(len(OUTPUTS))]
        names = [f"t{t:g} d{d:g} {OUTPUTS[o]}" for t, d, o in cand]
        cols = [logged(cov[f"{stem(t, d)}:{OUTPUTS[o]}"]) for t, d, o in cand]
        lt = np.log2([t for t, _, _ in cand])
        ld = np.log2([d / base for _, d, _ in cand])
        out_idx = np.array([o for _, _, o in cand])
        default = logged(cov[f"{stem(1.0, base)}:visits"])
        ecolog = logged(cov["ecoscape"])
        thetas = sorted({t for t, _ in configs})
        scales = sorted({d / base for _, d in configs})
        print(f"{species}: n={len(cells.counts)} cells, {len(cols)} candidates; "
              f"theta {[f'{t:g}' for t in thetas]}, d/d0 {[f'{s:g}' for s in scales]}", flush=True)
        for scheme, labels in {"spatial blocks": block_folds(cells),
                               "states": np.array(cells.state)}.items():
            folds = list(np.unique(labels))
            ref = np.array([score(cells.effort, cells.counts, ecolog[:, None], labels != f, labels == f)[0]
                            for f in folds])
            job = partial(outer_fold, labels=labels, effort=cells.effort, y=cells.counts, cols=cols,
                          default=default, lt=lt, ld=ld, out_idx=out_idx, lat=cells.lat, lng=cells.lng)
            with ProcessPoolExecutor() as pool:
                results = list(pool.map(job, folds))
            print(f"  [{scheme}, {len(folds)} folds; gains vs A_ecoscape (log)]")
            for arm in sorted(results[0][0], key=lambda a: -sum(r[0][a] for r in results)):
                s = np.array([r[0][arm] for r in results])
                print(f"    {arm:24s} vs A(log): {s.sum() - ref.sum():+8.1f}  "
                      f"folds beating A(log): {int((s > ref).sum())}/{len(s)}")
            for key in ("raw", "smoothed"):
                ks = [r[1][key] for r in results]
                common = max(set(ks), key=ks.count)
                print(f"    picks {key:9s} most common '{names[common]}' ({ks.count(common)}/{len(ks)}); "
                      f"distinct {len(set(ks))}")
            sys.stdout.flush()
        # Continuous optimum on all cells.
        allidx = np.arange(len(cells.counts))
        inner = inner_scores(cells.effort, cells.counts, cols, allidx, cells.lat, cells.lng)
        coefs = surface(lt, ld, out_idx, inner)
        box = ((lt.min(), lt.max()), (ld.min(), ld.max()))
        k = int(inner.argmax())
        print(f"  [all cells, inner 5-fold CV] best grid point '{names[k]}' "
              f"(score {inner[k] - inner[names.index(f't1 d{base:g} visits')]:+.1f} vs default)")
        for o, coef in enumerate(coefs):
            t, d, v, inside = continuous_max(coef, box)
            sel = out_idx == o
            resid = inner[sel] - quad_features(lt[sel], ld[sel]) @ coef
            print(f"    surface {OUTPUTS[o]:7s}: max at theta {2**t:.3g}, d {base * 2**d:.3g} "
                  f"({'interior' if inside else 'NOT interior'}); fit RMS residual {resid.std():.1f}, "
                  f"score range {np.ptp(inner[sel]):.1f}")
        print(flush=True)


if __name__ == "__main__":
    main()
