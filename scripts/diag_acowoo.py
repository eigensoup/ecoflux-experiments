"""Diagnose the Acorn Woodpecker held-out results state by state.

Prints, per held-out state, the number of cells, total birds, and the held-out
log-likelihood gain over effort-only of EcoScape and of the killed-network visits, plus the
correlation between the two covariates.
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import heldout_loglik, load_species


def logged(values: np.ndarray) -> np.ndarray:
    """Log transform with a small offset."""
    return np.log(values + 1e-3 * values[values > 0].mean())


def main() -> None:
    """Print the per-state diagnosis."""
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    species = sys.argv[3] if len(sys.argv) > 3 else "acowoo"
    d = sys.argv[4] if len(sys.argv) > 4 else "45"
    cells = load_species(root, species, derived=derived, arm_b_files=(f"arm_b_d{d}.csv",))
    eco = cells.covariates["ecoscape"]
    vis = logged(cells.covariates[f"arm_b_d{d}:visits"])
    base = heldout_loglik(cells, None)
    a = heldout_loglik(cells, eco)
    b = heldout_loglik(cells, vis)
    states = np.array(cells.state)
    print("state\tcells\tbirds\tfrac_zero\tA_gain\tB_gain\tcorr(A,B)")
    for k, state in enumerate(sorted(set(cells.state))):
        m = states == state
        corr = np.corrcoef(eco[m], vis[m])[0, 1]
        print(f"{state}\t{m.sum()}\t{cells.counts[m].sum():.0f}\t{np.mean(cells.counts[m] == 0):.2f}"
              f"\t{a[k] - base[k]:+.1f}\t{b[k] - base[k]:+.1f}\t{corr:.2f}")


if __name__ == "__main__":
    main()
