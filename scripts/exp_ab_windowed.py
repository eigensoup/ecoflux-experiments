"""Held-out comparison of exact windowed cumulative current (arm W) with the other arms.

Same protocol as ``exp_ab_heldout``: arms fixed in advance at the published radii, no tuning on
the held-out state. Arm W is ``exp_windowed_arm.py`` (note, Definition ``def:cc``); arm D is
the published Omniscape output; arm B is the killed network (one solve per raster).

Usage: ``uv run python exp_ab_windowed.py <US-Conform root> <derived dir> [species]``
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import heldout_loglik, load_species

DISPERSAL = {"acowoo": 45, "pilwoo": 42, "stejay": 22}


def logged(values: np.ndarray) -> np.ndarray:
    return np.log(values + 1e-3 * values[values > 0].mean())


def main() -> None:
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    species_list = sys.argv[3:] or ["stejay"]
    for species in species_list:
        d = DISPERSAL[species]
        cells = load_species(root, species, derived=derived,
                             arm_b_files=(f"arm_b_d{d}.csv", f"arm_w_r{d}.csv"))
        cov = cells.covariates
        arms = {
            "A_ecoscape": cov["ecoscape"],
            "A_ecoscape (log)": logged(cov["ecoscape"]),
            "D_omniscape (published)": cov["omniscape"],
            "D_omniscape (published, log)": logged(cov["omniscape"]),
            f"B_d{d}:visits (log)": logged(cov[f"arm_b_d{d}:visits"]),
            f"B_d{d}:current (log)": logged(cov[f"arm_b_d{d}:current"]),
            f"W_r{d}:windowed CC": cov[f"arm_w_r{d}:wcc"],
            f"W_r{d}:windowed CC (log)": logged(cov[f"arm_w_r{d}:wcc"]),
            f"W_r{d}:windowed CC in hab (log)": logged(cov[f"arm_w_r{d}:wcc_in_hab"]),
        }
        base = heldout_loglik(cells, None)
        scores = {name: heldout_loglik(cells, np.asarray(v)) for name, v in arms.items()}
        ref = scores["A_ecoscape"]
        corr = np.corrcoef(logged(cov[f"arm_w_r{d}:wcc"]), logged(cov[f"arm_b_d{d}:current"]))[0, 1]
        print(f"{species}: n={len(cells.counts)} cells, {len(base)} held-out states; "
              f"corr(log W, log B current) = {corr:.3f}")
        for name, s in sorted(scores.items(), key=lambda kv: -kv[1].sum()):
            print(f"  {name:34s} gain over effort={s.sum() - base.sum():8.1f}"
                  f"  vs A: {s.sum() - ref.sum():+8.1f}"
                  f"  states beating A: {int((s > ref).sum())}/{len(s)}")


if __name__ == "__main__":
    main()
