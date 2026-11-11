"""Regional baselines for ``exp_ab_select.py``: effort plus region dummies (no connectivity), and
EcoScape (log) with regional intercepts and slopes, both against EcoScape (log) with one slope.
Usage: ``uv run python -u diag_regional_baselines.py <US-Conform root> <derived dir> [coast]``"""
import sys
from pathlib import Path
import numpy as np
from ecoqs.validation import SPECIES, block_folds, load_species
from exp_ab_nested import DISPERSAL, logged, stem
from exp_ab_select import regional_design, regions_of, score

root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
coast = len(sys.argv) > 3 and sys.argv[3] == "coast"
print(f"# regions {'coast' if coast else 'default'}; gains vs A_ecoscape (log)")
for sp in SPECIES:
    c = load_species(root, sp, derived=derived, arm_b_files=(stem(1.0, DISPERSAL[sp]) + ".csv",))
    e = logged(c.covariates["ecoscape"]); b = logged(c.covariates[f"{stem(1.0, DISPERSAL[sp])}:visits"])
    reg = regions_of(np.array(c.state), coast)
    for scheme, lab in {"spatial blocks": block_folds(c), "states": np.array(c.state)}.items():
        tot = {k: 0.0 for k in ("A(log)", "effort + region", "A(log), regional slopes", "B default", "B default, regional slopes")}
        for f in np.unique(lab):
            tr, te = lab != f, lab == f
            names = sorted(set(reg[tr]))
            dummies = regional_design(np.zeros(len(reg)), reg, names)[:, :len(names) - 1]
            tot["A(log)"] += score(c.effort, c.counts, e[:, None], tr, te)[0]
            tot["effort + region"] += score(c.effort, c.counts, dummies if dummies.shape[1] else None, tr, te)[0]
            tot["A(log), regional slopes"] += score(c.effort, c.counts, regional_design(e, reg, names), tr, te)[0]
            tot["B default"] += score(c.effort, c.counts, b[:, None], tr, te)[0]
            tot["B default, regional slopes"] += score(c.effort, c.counts, regional_design(b, reg, names), tr, te)[0]
        print(f"{sp} [{scheme}] " + "  ".join(f"{k}: {v - tot['A(log)']:+.1f}" for k, v in tot.items() if k != "A(log)"), flush=True)
