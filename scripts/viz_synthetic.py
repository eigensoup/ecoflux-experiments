"""Synthetic landscapes for the visualization app: small grids built to show where ecoflux, EcoScape and
Omniscape differ, each run through the real tools.

Usage: ``viz_synthetic.py <viz root> [scenario,...]``

Writes ``<viz root>/synthetic/<scenario>/`` in the layout ``viz_web.py`` reads (see ``viz_tiles.py``):
``inputs/`` (terrain, habitat, permeability, Omniscape conductance, table), ``ecoflux/`` (psi, current),
``ecoscape/`` (repopulation, seed-2 repopulation, flow) and ``omniscape/cum_currmap.tif``, plus
``manifest.json`` with a ``story`` (what the scenario shows and what to look for).

Each grid is 260 x 260 px at 300 m in EPSG:3857 at the equator (so 300 m on the ground), with features kept
inside EcoScape's trimmed border of 4d. The land-cover classes and their transmission are fixed here:
habitat 1, good matrix 0.8, ordinary matrix 0.3, hostile matrix 0.05, barrier 0.01. Habitat pixels have
permeability 1 in every method (EcoScape: max(habitat, terrain)). Existing outputs are kept (delete a
scenario directory to rebuild it).
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_viz_export as ve  # noqa: E402

N = 260
RES = 300.0
HABITAT, GOOD, MATRIX, HOSTILE, BARRIER = 10, 3, 1, 4, 2
TABLE = {HABITAT: 1.0, GOOD: 0.8, MATRIX: 0.3, HOSTILE: 0.05, BARRIER: 0.01}


def square(a: np.ndarray, r0: int, c0: int, size: int, value=True) -> None:
    a[r0:r0 + size, c0:c0 + size] = value


def disc(a: np.ndarray, r: int, c: int, radius: float, value=True) -> None:
    yy, xx = np.ogrid[:N, :N]
    a[(yy - r) ** 2 + (xx - c) ** 2 <= radius**2] = value


def blank(cls=MATRIX):
    return np.full((N, N), cls, np.uint16), np.zeros((N, N), bool)


def corridor():
    t, h = blank(HOSTILE)
    square(h, 105, 60, 50)
    square(h, 105, 150, 50)
    t[128:132, 110:150] = GOOD
    return t, h


def pinch():
    t, h = blank(MATRIX)
    t[60:200, 128:132] = BARRIER
    t[126:134, 128:132] = MATRIX
    for r, c in [(80, 80), (130, 70), (180, 90), (80, 180), (130, 190), (180, 170)]:
        disc(h, r, c, 9)
    return t, h


def isolation():
    t, h = blank(MATRIX)
    disc(h, 130, 85, 26)
    disc(h, 95, 140, 7)
    disc(h, 175, 185, 7)
    return t, h


def edge():
    t, h = blank(MATRIX)
    square(h, 70, 70, 120)
    return t, h


def stepping_stones():
    t, h = blank(MATRIX)
    disc(h, 90, 70, 14)
    for c in (100, 125, 150, 175):
        disc(h, 90, c, 4)
    disc(h, 90, 200, 14)
    disc(h, 175, 70, 14)
    disc(h, 175, 200, 14)
    return t, h


def matrix_quality():
    t, h = blank(GOOD)
    t[:, 130:] = HOSTILE
    for r in (80, 130, 180):
        for c in (75, 105):
            disc(h, r, c, 8)
            disc(h, r, c + 105, 8)
    return t, h


STORIES = {
    "corridor": ("Corridor", corridor, 12,
                 "Two equal patches in hostile land, joined by a thin strip of good cover.",
                 "Omniscape puts its highest current in the strip, because every path between the patches runs through it. "
                 "ecoflux and EcoScape rank the patches highest and the strip below them: birds visit the strip, but spend "
                 "most of their time in habitat."),
    "pinch": ("Pinch point", pinch, 12,
              "A barrier splits the landscape, with a single gap; small patches on both sides.",
              "Omniscape concentrates current in the gap. ecoflux and EcoScape barely mark it, because a bird rarely "
              "needs to cross the barrier to reach its own side's patches. Switch to Movement to see the flow through the gap."),
    "isolation": ("Isolation", isolation, 12,
                  "A large patch, a small patch close to it, and a small patch far away.",
                  "The near small patch borrows visits from the large one; the far one does not. ecoflux and EcoScape both "
                  "rank the far patch lowest. Omniscape ranks by current, which depends on the patches' sizes and positions "
                  "in each window, not directly on visits."),
    "edge": ("Edge and core", edge, 12,
             "One large square patch in ordinary matrix.",
             "ecoflux and EcoScape are highest in the core and fall towards the edge, where birds wander out. "
             "Omniscape current is highest along the edges and corners, where current leaves the habitat."),
    "stepping-stones": ("Stepping stones", stepping_stones, 12,
                        "Two patch pairs of equal size: the top pair is linked by a chain of small patches, the bottom pair is not.",
                        "Compare the top and bottom patches: the stepping stones raise the top patches' connectivity in every "
                        "method, most visibly in Omniscape's current along the chain."),
    "matrix-quality": ("Matrix quality", matrix_quality, 12,
                       "The same habitat pattern twice: in good cover on the left, in hostile land on the right.",
                       "Every method ranks the left side higher. The difference is starkest in Omniscape, whose current "
                       "follows conductance; ecoflux and EcoScape show it as fewer visits around the right-hand patches."),
    "dispersal-short": ("Short dispersal", stepping_stones, 5,
                        "The stepping-stone landscape with a short dispersal distance (d = 5 px, 1.5 km).",
                        "With short dispersal the chain hardly helps: each patch is mostly on its own, in every method."),
    "dispersal-long": ("Long dispersal", stepping_stones, 25,
                       "The stepping-stone landscape with a long dispersal distance (d = 25 px, 7.5 km).",
                       "With long dispersal the whole landscape is connected and the maps smooth out; EcoScape's random "
                       "noise is easiest to see here against ecoflux's exact solution."),
}


def write_inputs(sd: Path, terrain: np.ndarray, hab: np.ndarray) -> dict:
    i = sd / "inputs"
    i.mkdir(parents=True, exist_ok=True)
    terrain = np.where(hab, HABITAT, terrain).astype(np.uint16)
    aff, crs = from_origin(0.0, N * RES, RES, RES), CRS.from_epsg(3857)
    table = np.zeros(65536, np.float32)
    for k, v in TABLE.items():
        table[k] = v
    p = table[terrain]
    p[hab] = 1.0
    ve.write(i / "terrain.tif", terrain, aff, crs, nodata=0)
    ve.write(i / "habitat.tif", hab.astype(np.uint16), aff, crs)
    ve.write(i / "habitat_c.tif", hab.astype(np.uint16), aff, crs)
    ve.write(i / "permeability.tif", p.astype(np.float32), aff, crs)
    ve.write(i / "transmission.tif", (1.0 + 10.0 * p).astype(np.float32), aff, crs, nodata=-9999.0)
    rows = "map_code,transmission\n" + "".join(f"{k},{v}\n" for k, v in TABLE.items())
    for name in ("transmission_refined_1.csv", "transmission_iucn.csv"):
        (i / name).write_text(rows)
    return {"shape": [N, N], "habitat_px": int(hab.sum())}


def ecoscape_seed2(sd: Path, d: int, emit) -> dict:
    target = sd / "ecoscape" / "repopulation_seed2.tif"
    if target.exists():
        return {}
    tmp = sd / "seed2-work"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    (tmp / "inputs").symlink_to((sd / "inputs").resolve())
    seed, ve.SEED = ve.SEED, "2"
    try:
        info = ve.run_ecoscape(tmp, d, emit)
    finally:
        ve.SEED = seed
    (tmp / "ecoscape" / "repopulation.tif").rename(target)
    shutil.rmtree(tmp)
    return info


def build(root: Path, key: str, emit) -> None:
    title, make, d, summary, look_for = STORIES[key]
    sd = root / "synthetic" / key
    grid = write_inputs(sd, *make())
    runs = {"ecoflux": ve.run_ecoflux(sd, d, None, emit)}
    runs["ecoscape"] = ve.run_ecoscape(sd, d, emit)
    runs["ecoscape_seed2"] = ecoscape_seed2(sd, d, emit)
    runs["ecoscape_flow"] = ve.run_ecoscape(sd, d, emit, flow=True)
    runs["omniscape"] = ve.run_omniscape(sd, d, emit)
    man = {"species": "synthetic", "region": key, "source": "synthetic", "source_label": "Synthetic landscape",
           "common": "Synthetic landscapes", "sci": "", "group": "synthetic", "hwi": 0, "aou": 0, "pick": None,
           "d_px": d, "res_m": RES, "grid": grid, "runs": runs,
           "story": {"title": title, "summary": summary, "look_for": look_for}}
    old = sd / "manifest.json"
    if old.exists():
        prev = json.loads(old.read_text()).get("runs", {})
        man["runs"] = {k: v or prev.get(k, {}) for k, v in runs.items()}
    old.write_text(json.dumps(man, indent=1))


def main() -> None:
    root = Path(sys.argv[1]).expanduser()
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(STORIES)
    for key in only:
        print(f"{key}:", flush=True)
        try:
            build(root, key, lambda s: print(s, flush=True))
            print(f"{key}: done", flush=True)
        except Exception as e:  # keep going: one failed scenario should not stop the rest
            print(f"{key}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()
