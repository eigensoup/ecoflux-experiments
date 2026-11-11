"""Leave-one-state-out comparison of the main arms, with no tuning on the held-out data.

Arms are fixed in advance, at the published dispersal distances: effort only, EcoScape (A),
Omniscape (D), and expected visits of the killed network (B). Each enters on a log scale and
on a linear scale. Reports the total held-out log-likelihood gain over effort only, and in how
many held-out states each arm beats EcoScape.

Usage: ``uv run python exp_ab_heldout.py <US-Conform root> <derived dir>``
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, heldout_loglik, load_species

DISPERSAL = {"acowoo": "45", "pilwoo": "42", "stejay": "22"}


def logged(values: np.ndarray) -> np.ndarray:
    """Log transform with a small offset, as in ``exp_ab_validation``."""
    return np.log(values + 1e-3 * values[values > 0].mean())


def main() -> None:
    """Print held-out log-likelihood gains."""
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    for species in SPECIES:
        d = DISPERSAL[species]
        cells = load_species(root, species, derived=derived, arm_b_files=(f"arm_b_d{d}.csv",))
        cov = cells.covariates
        arms = {
            "A_ecoscape": cov["ecoscape"],
            "A_ecoscape (log)": logged(cov["ecoscape"]),
            "D_omniscape": cov["omniscape"],
            "D_omniscape (log)": logged(cov["omniscape"]),
            "D_omniscape_in_hab": cov["omniscape_hab"],
            f"B_d{d}:visits (log)": logged(cov[f"arm_b_d{d}:visits"]),
            f"B_d{d}:current (log)": logged(cov[f"arm_b_d{d}:current"]),
        }
        base = heldout_loglik(cells, None)
        scores = {name: heldout_loglik(cells, v) for name, v in arms.items()}
        ref = scores["A_ecoscape"]
        print(f"{species}: n={len(cells.counts)} cells, {len(base)} held-out states")
        for name, s in sorted(scores.items(), key=lambda kv: -kv[1].sum()):
            print(f"  {name:24s} gain over effort={s.sum() - base.sum():8.1f}"
                  f"  vs A: {s.sum() - ref.sum():+8.1f}  states beating A: {int((s > ref).sum())}/{len(s)}")


if __name__ == "__main__":
    main()
