"""A/B validation: which connectivity covariate best predicts eBird abundance?

Rebuilds the paper's model set (Supplement S2) from the published Zenodo data and compares,
on identical grid cells:

* arm A: EcoScape connectivity (the paper's covariate);
* arm D: Omniscape cumulative current, averaged over the cell and over its habitat pixels;
* arm B: the current and expected visits of the killed EcoScape network, from
  ``exp_arm_b.py``, at the dispersal scales found in the derived directory.

Usage: ``uv run python exp_ab_validation.py <US-Conform root> [<derived dir>]``
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, load_species, model_set, report


def main() -> None:
    """Fit and report the model set for each species."""
    root = Path(sys.argv[1]).expanduser()
    derived = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else None
    for species in SPECIES:
        files: tuple[str, ...] = ()
        if derived is not None:
            names = {p.name for p in (derived / species).glob("US-*/arm_b_d*.csv")}
            files = tuple(sorted(names))
        cells = load_species(root, species, derived=derived, arm_b_files=files)
        raw = {"A_ecoscape": cells.covariates["ecoscape"],
               "D_omniscape": cells.covariates["omniscape"],
               "D_omniscape_in_hab": cells.covariates["omniscape_hab"]}
        for name, values in cells.covariates.items():
            if name.startswith("arm_b_"):
                raw["B_" + name[len("arm_b_"):]] = values
        # Every arm enters both linearly and on a log scale, so no arm gets a better transform.
        arms: dict[str, np.ndarray] = {}
        for name, values in raw.items():
            arms[name] = values
            arms[name + " (log)"] = np.log(values + 1e-3 * values[values > 0].mean())
        print(f"{species}: n={len(cells.counts)} cells, states={len(set(cells.state))}")
        for line in report(model_set(cells, arms)):
            print(line)


if __name__ == "__main__":
    main()
