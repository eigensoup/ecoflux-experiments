"""Compare certified arm B tables with the earlier (uncertified) ones, cell by cell.

Prints, per species, the largest relative difference of each covariate over all cells, and
the held-out spatial-block gain of the certified visits covariate against EcoScape.
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, fold_loglik, load_species

DISPERSAL = {"acowoo": "45", "pilwoo": "42", "stejay": "22"}


def logged(values: np.ndarray) -> np.ndarray:
    """Log transform with a small offset."""
    return np.log(values + 1e-3 * values[values > 0].mean())


def main() -> None:
    """Print agreement and held-out gains."""
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    for species in SPECIES:
        d = DISPERSAL[species]
        cells = load_species(root, species, derived=derived,
                             arm_b_files=(f"arm_b_d{d}.csv", f"cert_arm_b_d{d}.csv"))
        cov = cells.covariates
        diffs = []
        for col in ("visits", "visits_in_hab", "current", "current_in_hab"):
            old, new = cov[f"arm_b_d{d}:{col}"], cov[f"cert_arm_b_d{d}:{col}"]
            scale = np.abs(old).max()
            diffs.append(f"{col}={np.abs(new - old).max() / scale:.1e}")
        labels = block_folds(cells)
        base, _ = fold_loglik(cells, None, labels)
        a, _ = fold_loglik(cells, cov["ecoscape"], labels)
        b_old, _ = fold_loglik(cells, logged(cov[f"arm_b_d{d}:visits"]), labels)
        b_new, _ = fold_loglik(cells, logged(cov[f"cert_arm_b_d{d}:visits"]), labels)
        print(f"{species}: max rel. diff {' '.join(diffs)}; held-out vs EcoScape: "
              f"old {b_old.sum() - a.sum():+.2f}, certified {b_new.sum() - a.sum():+.2f}")


if __name__ == "__main__":
    main()
