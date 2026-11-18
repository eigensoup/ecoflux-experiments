"""Fixed-rule choice of (species, states) for ``ecoscape-new``, written before any comparison was run.

The rule uses only data from before both test periods: BBS routes with a detection in P0 =
2000-2011 (``y_P0_route > 0`` in experiment C's per-route tables), counted per state. It never looks
at P1/P2 or at any model's score.

* Species: in each group of ``GROUPS``, the ``PER_GROUP`` species with the most P0-detection routes
  (statistical power), excluding the archive species; plus the archive species in ``CHECKS``,
  rerun through this pipeline as a check against the archive results.
* States: per species, the ``PER_SPECIES`` states with the most P0-detection routes, among states
  whose tile (bounding box + 100 km at 300 m) is at most ``MAX_TILE_MPX`` million pixels (EcoScape
  cost) and that have at least ``MIN_ROUTES`` P0-detection routes.

Usage: ``select_ecoscape_cases.py <layers dir> <bbs dir> <tiger shp> <species.csv> [max tile Mpx]``.
Prints the table and the ``--set case=...`` value; writes cases_ecoscape_new.txt in out/.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import shapefile
from rasterio.warp import transform_bounds

from ecoqs.bbs import load_routes
from ecoqs.out import out_path

GROUPS = ("eastern forest", "western forest", "grassland", "shrubland")
PER_GROUP, PER_SPECIES, MIN_ROUTES = 2, 3, 15
CHECKS = ("pilwoo", "stejay")
PADDING, RES = 100_000.0, 300.0


def main() -> None:
    layers, bbs, tiger, table = (Path(a).expanduser() for a in sys.argv[1:5])
    max_mpx = float(sys.argv[5]) if len(sys.argv) > 5 else 25.0
    rows = list(csv.DictReader(table.open()))
    state_of = {r.rteno: r.state[3:] for r in load_routes(bbs, tiger)}
    rd = shapefile.Reader(str(tiger))
    mpx = {}
    for rec, shp in zip(rd.records(), rd.shapes()):
        l, b, r, t = transform_bounds("EPSG:4269", "EPSG:5070", *shp.bbox, densify_pts=101)
        mpx[rec["STUSPS"]] = (r - l + 2 * PADDING) * (t - b + 2 * PADDING) / RES**2 / 1e6

    det: dict[str, Counter] = {}
    for row in rows:
        f = layers / row["key"] / "bbs_cov_600m.csv"
        if not f.exists():
            continue
        c = Counter()
        with f.open() as fh:
            for r in csv.DictReader(fh):
                if r["y_P0_route"] and float(r["y_P0_route"]) > 0 and int(r["route"]) in state_of:
                    c[state_of[int(r["route"])]] += 1
        det[row["key"]] = c

    def states(sp):
        ok = [(n, s) for s, n in det[sp].items() if mpx.get(s, 1e9) <= max_mpx and n >= MIN_ROUTES]
        return [s for n, s in sorted(ok, reverse=True)[:PER_SPECIES]]

    chosen = []
    for g in GROUPS:
        cand = [r["key"] for r in rows if r["group"] == g and r["key"] in det and r["key"] not in CHECKS]
        cand = [k for k in cand if len(states(k)) >= 2]
        chosen += sorted(cand, key=lambda k: -sum(det[k][s] for s in states(k)))[:PER_GROUP]
    chosen += [k for k in CHECKS if k in det]

    common = {r["key"]: (r["common"], r["group"]) for r in rows}
    lines = [f"# rule: {PER_GROUP} per group by P0-detection routes in the chosen states; states = top "
             f"{PER_SPECIES} by P0-detection routes with tile <= {max_mpx:g}M px and >= {MIN_ROUTES} routes"]
    for k in chosen:
        lines.append(f"{k:7s} {common[k][1]:15s} {common[k][0]:28s} "
                     + "  ".join(f"{s} ({det[k][s]} routes, {mpx[s]:.0f}M px)" for s in states(k)))
    case = ",".join(f"{k}:{'+'.join(states(k))}" for k in chosen)
    lines.append(f"\ncase = {case}")
    text = "\n".join(lines) + "\n"
    out_path("cases_ecoscape_new.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
