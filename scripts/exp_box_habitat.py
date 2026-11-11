"""Is a short optimal dispersal length just the 3 x 3-pixel eBird cell showing through?

Arms: the habitat fraction in a square window of width ``w`` pixels centred on each cell
pixel, then averaged over the cell's 3 x 3 pixels (``w = 1`` is the cell's own habitat
fraction), against the frozen network pick and habitat-amount pick of ``exp_bbs.py``. If the
cell's own habitat fraction does as well as the pick, the short optimum says only that
*local habitat* predicts counts at the cell's support; if a wider box is needed, the scale is
real. Scores are held-out log-likelihood gains over effort only (spatial blocks, states).

Usage: ``uv run python -u exp_box_habitat.py <US-Conform root> <derived dir> [species,...]``
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from ecoqs.arm_b import cell_averages, load_state
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged, stem
from exp_ab_select import score
from exp_bbs import FROZEN

WIDTHS = (1, 3, 5, 9, 17, 33)


def main() -> None:
    root, derived = (Path(a).expanduser() for a in sys.argv[1:3])
    species_list = sys.argv[3].split(",") if len(sys.argv) > 3 else list(FROZEN)
    for species in species_list:
        for sd in sorted((root / species).glob("US-*")):
            _, habitat, affine, crs = load_state(sd, 1.0)
            surf = {f"w{w}": uniform_filter((habitat > 0).astype(float), size=w, mode="constant") for w in WIDTHS}
            obs = list(read_csv(sd / "Output" / ECOSCAPE_DIR / "observations.csv").values())
            cells = cell_averages(obs, surf, habitat, affine, crs)
            with (derived / species / sd.name / "arm_box.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Square", *surf])
                for sq, v in cells.items():
                    w.writerow([sq, *(v[k] for k in surf)])
        (t, d), d_ha = FROZEN[species]
        files = (stem(t, d) + ".csv", f"arm_b_t0_d{d_ha:g}.csv", "arm_box.csv")
        cells = load_species(root, species, derived=derived, arm_b_files=files)
        c = cells.covariates
        arms = {"EcoScape": c["ecoscape"], f"network pick (theta {t:g}, d {d:g})": c[f"{stem(t, d)}:visits"],
                f"habitat amount (d {d_ha:g})": c[f"arm_b_t0_d{d_ha:g}:visits"]}
        arms |= {f"habitat in {w} x {w} box": c[f"arm_box:w{w}"] for w in WIDTHS}
        print(f"{species}: {len(cells.counts)} cells")
        for scheme, lab in {"spatial blocks": block_folds(cells), "states": np.array(cells.state)}.items():
            folds = np.unique(lab)
            base = sum(score(cells.effort, cells.counts, None, lab != f, lab == f)[0] for f in folds)
            print(f"  [{scheme}, {len(folds)} folds; gain over effort only]")
            for name, v in arms.items():
                s = sum(score(cells.effort, cells.counts, logged(v)[:, None], lab != f, lab == f)[0] for f in folds)
                print(f"    {name:38s} {s - base:+8.1f}")
        print(flush=True)


if __name__ == "__main__":
    main()
