"""State-tile maps for the visualization app, from rasters earlier runs already produced.

Usage: ``viz_tiles.py archive <US-Conform dir> <viz root> <species.csv> [species,...]``
   or: ``viz_tiles.py ecoscape-new <ecoscape-new tiles dir> <viz root> <species.csv> <experiment C out dir> [species,...]``

Writes ``<viz root>/<species>/<state>/`` (``<state>-new`` for ecoscape-new tiles of archive species) in the layout ``viz_web.py`` reads (see ``exp_viz_export.py``):
existing baseline rasters are symlinked, never recomputed; only ecoflux is solved (seconds per tile).

* ``archive``: the EcoScape reproduction archive's published state tiles (acowoo, stejay, pilwoo; Web
  Mercator, ~300 m / cos(lat)). EcoScape: the published accuracy run (``Cv4 ... cauchy:True ...``)
  ``repopulation.tif`` and its flow ``gradient.tif``; Omniscape: the published ``cum_currmap.tif``.
  ecoflux as ``exp_bbs`` / ``bbs-compare`` solve it: ``network default`` (theta 1, the refined
  table, habitat p = 1, the published d) and ``network eBird pick`` (``exp_bbs.FROZEN``).
* ``ecoscape-new``: the 10 species x 3 states of ``ecoscape-new`` (Albers 300 m, IUCN habitat, the
  Status & Trends-refined table, d = int(HWI dispersal)). EcoScape: ``repopulation.tif`` of the paper
  configuration and, when present, of the seed-2 rerun; no Omniscape. ecoflux: the default (theta 1,
  same table, habitat and d) and experiment C's frozen pick on the same habitat, as
  ``exp_ecoscape_newspecies.py`` solves them.

ecoflux is solved with the ``ecoflux solve`` CLI (rtol 1e-6); ``current.tif`` is the node current of
the default solve. Existing outputs are kept (delete a tile directory to rebuild it).
"""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_viz_export import ecoflux_solve, lut, node_current, write  # noqa: E402

ES = "Cv4_distance:1_scale_permeability:1_cauchy:True_permeability:True_num_simulations:1000"
ES_FLOW = "Cv4-Flow_distance:1_scale_permeability:1_cauchy:True_permeability:True_num_simulations:1000"
ARCHIVE_D = {"acowoo": 45, "stejay": 22, "pilwoo": 42}  # published int() of the HWI dispersal, px
ARCHIVE_PICK = {"acowoo": (0.0625, 180.0), "pilwoo": (1.0, 2.625), "stejay": (0.25, 5.5)}  # exp_bbs.FROZEN


def link(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def permeability(table: Path, terrain: Path, habitat: Path, out: Path, theta: float = 1.0) -> None:
    """p = table[terrain]^theta, 1 on habitat (``ecoqs.arm_b.load_state``)."""
    with rasterio.open(terrain) as s:
        t, aff, crs = s.read(1), s.transform, s.crs
    with rasterio.open(habitat) as s:
        h = s.read(1) > 0
    p = lut(table)[t] ** theta
    p[h] = 1.0
    write(out, p.astype(np.float32), aff, crs)


def solve_ecoflux(td: Path, d: float, pick: tuple[float, float] | None, info: dict) -> None:
    i, out = td / "inputs", td / "ecoflux"
    out.mkdir(exist_ok=True)
    if not (out / "psi.tif").exists():
        info["psi"] = ecoflux_solve(["--habitat", i / "habitat.tif", "--permeability", i / "permeability.tif",
                                     "-d", f"{d:g}"], out / "psi.tif")
    if not (out / "current.tif").exists():
        with rasterio.open(out / "psi.tif") as s:
            psi, aff, crs = s.read(1), s.transform, s.crs
        with rasterio.open(i / "permeability.tif") as s:
            p = s.read(1)
        write(out / "current.tif", node_current(psi, p, 1.5 / d**2), aff, crs)
    if pick and not (out / "pick.tif").exists():
        theta, d_pick = pick
        info["pick"] = ecoflux_solve(["--habitat", i / "habitat.tif", "--terrain", i / "terrain.tif", "--table",
                                      i / "transmission_refined_1.csv", "--theta", f"{theta:g}", "-d", f"{d_pick:g}"],
                                     out / "pick.tif")


def build(td: Path, man: dict, src: dict[str, Path], d: float, pick) -> None:
    """Link inputs and baselines into ``td``, solve ecoflux, write the manifest."""
    i = td / "inputs"
    link(src["habitat"], i / "habitat.tif")
    link(src["terrain"], i / "terrain.tif")
    link(src["table"], i / "transmission_refined_1.csv")
    if not (i / "permeability.tif").exists():
        permeability(i / "transmission_refined_1.csv", i / "terrain.tif", i / "habitat.tif", i / "permeability.tif")
    for key, rel in (("repopulation", "ecoscape/repopulation.tif"), ("repopulation_seed2", "ecoscape/repopulation_seed2.tif"),
                     ("flow", "ecoscape/flow.tif"), ("omniscape", "omniscape/cum_currmap.tif")):
        if key in src and src[key].exists():
            link(src[key], td / rel)
    mpath = td / "manifest.json"
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    runs = old.get("runs", {})
    info = {}
    solve_ecoflux(td, d, pick, info)
    if info:
        runs["ecoflux"] = info
    with rasterio.open(i / "habitat.tif") as s:
        shape, res, hab_px = s.shape, abs(s.transform.a), int((s.read(1) > 0).sum())
    man |= {"d_px": d, "res_m": res, "grid": {"shape": list(shape), "habitat_px": hab_px}, "runs": runs,
            "sources": {k: str(v) for k, v in src.items()}}
    mpath.write_text(json.dumps(man, indent=1))


def species_rows(table: Path) -> dict:
    return {r["key"]: r for r in csv.DictReader(table.open())}


def archive(conform: Path, root: Path, rows: dict, only) -> None:
    for sp in only or list(ARCHIVE_D):
        r = rows[sp]
        for sd in sorted(conform.glob(f"{sp}/US-*")):
            st = sd.name
            src = {"habitat": sd / "habitat.tif", "terrain": sd / "terrain.tif", "table": sd / "transmission_refined_1.csv",
                   "repopulation": sd / "Output" / ES / "repopulation.tif", "flow": sd / "Output" / ES_FLOW / "gradient.tif",
                   "omniscape": conform / "Omniscape" / "output" / f"{sp}_{st}" / "cum_currmap.tif"}
            theta, d_pick = ARCHIVE_PICK[sp]
            man = {"species": sp, "region": st, "source": "archive", "common": r["common"], "sci": r["sci"],
                   "group": r["group"], "hwi": r["hwi"], "aou": r["aou"],
                   "source_label": "EcoScape reproduction archive: published EcoScape and Omniscape rasters",
                   "pick": {"label": "eBird-tuned", "table": "st", "theta": theta, "d_px": d_pick}}
            build(root / sp / st, man, src, float(ARCHIVE_D[sp]), (theta, d_pick))
            print(f"{sp} {st}: done", flush=True)


def frozen_pick(c_out: Path, sp: str):
    text = next(c_out.glob(f"results_layers_{sp}*600m.txt")).read_text()
    m = re.search(r"frozen: network net (\w+) t([\d.]+) d([\d.]+),", text)
    return m[1], float(m[2]), float(m[3])


def ecoscape_new(tiles: Path, root: Path, rows: dict, c_out: Path, only) -> None:
    for sd in sorted(tiles.glob("*/US-*")):
        sp, st = sd.parent.name, sd.name
        if only and sp not in only:
            continue
        rep = sd / "Output" / ES / "repopulation.tif"
        if not rep.exists():
            print(f"{sp} {st}: no EcoScape raster; skipped", flush=True)
            continue
        r = rows[sp]
        d = int(float(r["dispersal_px"]))
        tab, theta, d_pick = frozen_pick(c_out, sp)
        src = {"habitat": sd / "habitat.tif", "terrain": sd / "terrain.tif", "table": sd / "transmission_refined_1.csv",
               "repopulation": rep, "repopulation_seed2": sd / "Output" / f"{ES}_seed2" / "repopulation.tif"}
        if tab != "st":  # the pick's table differs from EcoScape's: solve it on the IUCN table
            src["table_pick"] = sd / "transmission_iucn.csv"
        # Archive species also have archive tiles for some of these states: keep the two sources apart.
        region = f"{st}-new" if sp in ARCHIVE_D else st
        man = {"species": sp, "region": region, "source": "ecoscape-new", "common": r["common"], "sci": r["sci"],
               "group": r["group"], "hwi": r["hwi"], "aou": r["aou"],
               "source_label": "ecoscape-new: EcoScape (paper configuration) rerun on the 50-species layers",
               "pick": {"label": "BBS-tuned", "table": tab, "theta": theta, "d_px": d_pick}}
        td = root / sp / region
        build(td, man, src, float(d), (theta, d_pick) if tab == "st" else None)
        if tab != "st" and not (td / "ecoflux" / "pick.tif").exists():
            i = td / "inputs"
            link(src["table_pick"], i / "transmission_iucn.csv")
            ecoflux_solve(["--habitat", i / "habitat.tif", "--terrain", i / "terrain.tif", "--table", i / "transmission_iucn.csv",
                           "--theta", f"{theta:g}", "-d", f"{d_pick:g}"], td / "ecoflux" / "pick.tif")
        print(f"{sp} {st}: done", flush=True)


def main() -> None:
    mode = sys.argv[1]
    if mode == "archive":
        conform, root, table = (Path(a).expanduser() for a in sys.argv[2:5])
        only = sys.argv[5].split(",") if len(sys.argv) > 5 else None
        archive(conform, root, species_rows(table), only)
    elif mode == "ecoscape-new":
        tiles, root, table, c_out = (Path(a).expanduser() for a in sys.argv[2:6])
        only = sys.argv[6].split(",") if len(sys.argv) > 6 else None
        ecoscape_new(tiles, root, species_rows(table), c_out, only)
    else:
        sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
