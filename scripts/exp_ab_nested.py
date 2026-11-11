"""Nested spatial cross-validation of the connectivity arms.

Outer folds are 1-degree spatial blocks (10 folds), and also leave-one-state-out. Fixed arms:
effort only, EcoScape (A, linear and log), Omniscape (D, linear and log), and the default
killed network (B: theta = 1, published radius, visits, log). The tuned arm ``B*`` picks,
**inside each outer fold and using only its training cells**, the configuration (theta,
dispersal scale, visits or current) with the highest training log-likelihood. All candidates
have the same number of parameters, so this is selection by training AIC. Its held-out score
is therefore an honest estimate of the tuned model.

Usage: ``uv run python exp_ab_nested.py <US-Conform root> <derived dir> [thetas] [scales]``
where ``thetas`` and ``scales`` are comma-separated grids (defaults below).
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, fold_loglik, load_species

DISPERSAL = {"acowoo": 45.0, "pilwoo": 42.0, "stejay": 22.0}
THETAS = (0.5, 1.0, 2.0, 4.0)
SCALES = (0.5, 1.0, 2.0)
OUTPUTS = ("visits", "current")


def logged(values: np.ndarray) -> np.ndarray:
    """Log transform with a small offset."""
    return np.log(values + 1e-3 * values[values > 0].mean())


def stem(theta: float, d: float) -> str:
    """File stem of an arm B table."""
    return f"arm_b_d{d:g}" if theta == 1.0 else f"arm_b_t{theta:g}_d{d:g}"


def main() -> None:
    """Print outer-fold held-out gains for fixed and tuned arms."""
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    thetas = tuple(float(a) for a in sys.argv[3].split(",")) if len(sys.argv) > 3 else THETAS
    scales = tuple(float(a) for a in sys.argv[4].split(",")) if len(sys.argv) > 4 else SCALES
    print(f"# grid: theta {thetas}, dispersal scale {scales}")
    for species in SPECIES:
        configs = [(t, DISPERSAL[species] * s) for t in thetas for s in scales]
        files = tuple(stem(t, d) + ".csv" for t, d in configs)
        mixture = f"arm_m_d{DISPERSAL[species]:g}"
        with_mixture = all((derived / species / st / f"{mixture}.csv").exists()
                           for st in [x.name for x in (root / species).glob("US-*")])
        if with_mixture:
            files = files + (mixture + ".csv",)
        cells = load_species(root, species, derived=derived, arm_b_files=files)
        cov = cells.covariates
        fixed = {
            "A_ecoscape": cov["ecoscape"],
            "A_ecoscape (log)": logged(cov["ecoscape"]),
            "D_omniscape": cov["omniscape"],
            "D_omniscape (log)": logged(cov["omniscape"]),
            "B default (log visits)": logged(cov[f"{stem(1.0, DISPERSAL[species])}:visits"]),
        }
        if with_mixture:
            fixed["B half-Cauchy mixture (log visits)"] = logged(cov[f"{mixture}:visits"])
        candidates = {f"t{t:g} d{d:g} {o}": logged(cov[f"{stem(t, d)}:{o}"])
                      for t, d in configs for o in OUTPUTS}
        schemes = {"spatial blocks": block_folds(cells), "states": np.array(cells.state)}
        print(f"{species}: n={len(cells.counts)} cells, {len(candidates)} B candidates")
        for scheme, labels in schemes.items():
            base, _ = fold_loglik(cells, None, labels)
            scores = {name: fold_loglik(cells, v, labels)[0] for name, v in fixed.items()}
            cand = {name: fold_loglik(cells, v, labels) for name, v in candidates.items()}
            names = list(cand)
            train = np.array([cand[n][1] for n in names])
            test = np.array([cand[n][0] for n in names])
            chosen = train.argmax(0)
            scores["B* (tuned in fold)"] = test[chosen, np.arange(test.shape[1])]
            picks = [names[i] for i in chosen]
            ref = scores["A_ecoscape"]
            print(f"  [{scheme}, {len(base)} folds]")
            for name, s in sorted(scores.items(), key=lambda kv: -kv[1].sum()):
                print(f"    {name:24s} gain over effort={s.sum() - base.sum():8.1f}"
                      f"  vs A: {s.sum() - ref.sum():+8.1f}  folds beating A: {int((s > ref).sum())}/{len(s)}")
            common = max(set(picks), key=picks.count)
            print(f"    B* picks: most common '{common}' ({picks.count(common)}/{len(picks)} folds)")


if __name__ == "__main__":
    main()
