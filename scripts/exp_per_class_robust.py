"""Robustness of the pilwoo per-class BBS gain to the clipped, unidentified groups.

``exp_per_class.py`` gave beta = forest +3 (clip), shrubland +1.46, grassland -3 (clip),
artificial -2.36, other -2.19 for Pileated Woodpecker; forest and grassland have near-zero
sensitivity (mean |z| 0.000 and 0.005). Re-score BBS routes with those two set to 0, and
with each identified group alone, all frozen from eBird.

Usage: ``uv run python -u exp_per_class_robust.py <US-Conform root> <derived dir> <bbs dir> <tiger shp>``
"""
import sys
from pathlib import Path

import numpy as np

from ecoqs.bbs import load_routes, runs, stop_counts
from exp_bbs import AOU, YEARS, blocks, report
from exp_per_class import state_pass

FULL = {"forest": 3.0, "shrubland": 1.46, "grassland": -3.0, "artificial": -2.36, "other": -2.19}
VARIANTS = {"full fit": FULL,
            "identified groups only": {"shrubland": 1.46, "artificial": -2.36, "other": -2.19},
            "artificial only": {"artificial": -2.36},
            "other only": {"other": -2.19},
            "shrubland only": {"shrubland": 1.46}}


def main() -> None:
    root, derived, bbs, tiger = (Path(a).expanduser() for a in sys.argv[1:5])
    sp = "pilwoo"
    routes = load_routes(bbs, tiger)
    rr = runs(bbs, YEARS)
    states = sorted((root / sp).glob("US-*"))
    base = {}
    for sd in states:
        base |= state_pass(sd, sp, {}, True, routes, rr, derived, "0")
    var = {}
    for name, beta in VARIANTS.items():
        out = {}
        for sd in states:
            out |= state_pass(sd, sp, beta, False, routes, rr, derived, "tmp")
        var[name] = out
        print(f"  solved {name}", flush=True)
    counts = stop_counts(bbs, AOU[sp], {r for v in rr.values() for r in v})
    rows = []
    for key, (r, per, hab) in base.items():
        arms = {"network eBird pick": per["visits"], "habitat amount": per["habitat amount"],
                "EcoScape": per["EcoScape"]} | {n: v[key][1]["visits"] for n, v in var.items()}
        valid = np.all([~np.isnan(v) for v in arms.values()], axis=0)
        if valid.sum() < 40 or np.nanmax(hab[valid]) <= 0:
            continue
        tot = np.sum([counts.get(i, np.zeros(50)) for i in rr[key]], axis=0)
        rows.append((r, len(rr[key]), tot[valid].sum(), valid.sum(), {n: v[valid].mean() for n, v in arms.items()}))
    y = np.array([x[2] for x in rows])
    eff = np.array([[np.log(x[1]), np.log(x[3])] for x in rows])
    cov = {n: np.array([x[4][n] for x in rows]) for n in rows[0][4]}
    lat = np.array([x[0].lat for x in rows]); lng = np.array([x[0].lng for x in rows])
    report(f"pilwoo BBS routes ({len(rows)})", y, eff, cov,
           {"spatial blocks": blocks(lat, lng), "states": np.array([x[0].state for x in rows])})


if __name__ == "__main__":
    main()
