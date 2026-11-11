"""New species from BBS alone: select on 2000-2011, test on 2012-2018 and 2019-2025.

Usage: ``uv run python -u exp_bbs_newspecies.py <data dir> <derived dir> <bbs dir> <species,...>``
where species are keys of ``SPECIES``. Output: results_new_<species>.txt.

Only three species have EcoScape layers (eBird range maps, IUCN habitat tables). For other
species these are replaced as follows, and every replacement is a stated assumption:

* Region: eastern North America, ``REGION`` (lon/lat box), Albers 300 m plus EcoScape's 100 km
  padding. Routes are kept only if their start lies inside ``REGION``, so every route is at
  least 100 km from the grid edge.
* Habitat: forest land cover (classes 100-109), as for Steller's Jay and Pileated Woodpecker.
* Range: union of ``RANGE_KM`` discs around routes with a detection in the selection period
  P0 = 2000-2011 (EcoScape uses eBird range maps; this uses only data before the test periods).
* Permeability: Pileated Woodpecker's transmission table (a forest species), raised to theta.

Candidates: the killed network at theta in ``THETAS`` and d in ``DS`` (visits), and habitat
amount (theta = 0) at each d. Each candidate is one CG solve on the whole region; its disc
means at each route start are kept and the raster is dropped.

Protocol:
1. P0 (2000-2011): score every candidate by spatial-block CV (gain over effort only, route
   response = all 50 stops, disc ``ROUTE_KM``); freeze the best network and best habitat
   amount.
2. P1 (2012-2018) and P2 (2019-2025), untouched by selection: spatial-block CV gains of the
   frozen arms against forest fraction in the same disc (does connectivity beat plain habitat?),
   for the route response and the start response (stops 1-5, disc ``START_KM``).

Pileated Woodpecker is included as a control: its eBird pick was theta 1, d 2.625.
"""

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio import features
from rasterio.warp import transform, transform_bounds

from ecoqs.out import out_path, progress
from ecoqs.bbs import load_starts, runs, stop_counts
from ecoqs.metrics import metrics
from ecoqs.grid import ALBERS, FOREST, PADDING, Grid, build_layers
from exp_ab_nested import logged
from exp_bbs import blocks, visits
from exp_continent import gains
from exp_continental import disc_mean

SPECIES = {  # key: (AOU, name)
    "pilwoo": (4050, "Pileated Woodpecker (control)"),
    "rebwoo": (4090, "Red-bellied Woodpecker"),
    "tuftit": (7310, "Tufted Titmouse"),
    "whbnut": (7270, "White-breasted Nuthatch"),
    "woothr": (7550, "Wood Thrush"),
    "ovenbi": (6740, "Ovenbird"),
    "acafly": (4650, "Acadian Flycatcher"),
    "haiwoo": (3930, "Hairy Woodpecker"),
    "scatan": (6080, "Scarlet Tanager"),
    "carchi": (7360, "Carolina Chickadee"),
    "dowwoo": (3940, "Downy Woodpecker"),
    "reevir": (6240, "Red-eyed Vireo"),
    "eawpew": (4610, "Eastern Wood-Pewee"),
    "bawwar": (6360, "Black-and-white Warbler"),
    "hoowar": (6840, "Hooded Warbler"),
    "wewwar": (6390, "Worm-eating Warbler"),
    "kenwar": (6770, "Kentucky Warbler"),
    "cerwar": (6580, "Cerulean Warbler"),
    "louwat": (6760, "Louisiana Waterthrush"),
    "yetvir": (6280, "Yellow-throated Vireo"),
    "veery": (7560, "Veery"),
    "btnwar": (6670, "Black-throated Green Warbler"),
    "grcfly": (4520, "Great Crested Flycatcher"),
    "blujay": (4770, "Blue Jay"),
}
REGION = (-92.0, 30.0, -70.0, 46.0)
RES = 300.0
P0, P1, P2 = (2000, 2011), (2012, 2018), (2019, 2025)
RANGE_KM = float(os.environ.get("RANGE_KM", "100"))  # sensitivity runs set RANGE_KM; output gets a suffix
# THETAS / DS env vars (comma lists) extend the grid; output then gets suffix "_ext".
THETAS = tuple(float(v) for v in os.environ.get("THETAS", "0.25,0.5,1,2").split(","))
DS = tuple(float(v) for v in os.environ.get("DS", "2.625,5.5,11.25,22.5").split(","))
SUFFIX = ("" if RANGE_KM == 100.0 else f"_range{RANGE_KM:g}") + (
    "" if (THETAS, DS) == ((0.25, 0.5, 1.0, 2.0), (2.625, 5.5, 11.25, 22.5)) else "_ext")
START_KM, ROUTE_KM = 3.5, 20.0
STOPS = {"start": slice(0, 5), "route": slice(0, 50)}
COUNTRIES = ("840", "124")


def region_grid() -> Grid:
    l, b, r, t = transform_bounds("EPSG:4326", ALBERS, *REGION, densify_pts=101)
    l, b = np.floor((l - PADDING) / RES) * RES, np.floor((b - PADDING) / RES) * RES
    W, H = int(np.ceil((r + PADDING - l) / RES)), int(np.ceil((t + PADDING - b) / RES))
    return Grid(ALBERS, Affine(RES, 0, l, 0, -RES, b + H * RES), (H, W))


def terrain_layer(grid: Grid, data: Path, cache: Path) -> np.ndarray:
    if cache.exists():
        return np.load(cache)
    box = shapely.geometry.mapping(shapely.box(grid.transform.c, grid.transform.f + grid.shape[0] * grid.transform.e,
                                               grid.transform.c + grid.shape[1] * grid.transform.a, grid.transform.f))
    lc = data / "terrain_inputs" / "iucn_habitatclassification_composite_lvl2_ver004.tif"
    terrain, _ = build_layers(grid, lc, None, FOREST, range_geom=box, exact=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, terrain)
    return terrain


def run_species(sp, data, derived, bbs, grid, terrain, lut, starts, rr, emit):
    t0 = time.time()
    aou, name = SPECIES[sp]
    ids = {i for r in rr.values() for v in r.values() for i in v}
    counts = stop_counts(bbs, aou, ids)
    emit(f"# {sp}: {name}, AOU {aou}; grid {grid.shape[0]}x{grid.shape[1]} = {grid.shape[0] * grid.shape[1] / 1e6:.0f}M px; "
         f"counts read {time.time() - t0:.0f} s")

    def total(k, period, s):
        return float(np.sum([counts.get(i, np.zeros(50))[STOPS[s]].sum() for i in rr[period][k]]))

    # Range from P0 detections.
    det = [k for k in rr["P0"] if k in starts and total(k, "P0", "route") > 0]
    if len(det) < 30:
        emit(f"  only {len(det)} routes with P0 detections; skipped")
        return
    xs, ys = transform("EPSG:4326", ALBERS, [starts[k][2] for k in det], [starts[k][3] for k in det])
    rng = shapely.union_all([shapely.Point(x, y).buffer(RANGE_KM * 1000.0, 32) for x, y in zip(xs, ys)])
    inside = features.geometry_mask([shapely.geometry.mapping(rng)], out_shape=grid.shape, transform=grid.transform,
                                    invert=True)
    hab = np.isin(terrain, FOREST) & inside
    emit(f"  range: {len(det)} routes with P0 detections, +{RANGE_KM:g} km; {int(hab.sum())} habitat px, "
         f"{time.time() - t0:.0f} s")

    # Routes: start inside REGION, some habitat within ROUTE_KM.
    keys = [k for k in starts if REGION[0] <= starts[k][2] <= REGION[2] and REGION[1] <= starts[k][3] <= REGION[3]
            and any(k in rr[p] for p in rr)]
    xs, ys = transform("EPSG:4326", ALBERS, [starts[k][2] for k in keys], [starts[k][3] for k in keys])
    pos = dict(zip(keys, zip(xs, ys)))
    rad = {"start": START_KM * 1000.0 / RES, "route": ROUTE_KM * 1000.0 / RES}

    def discs(a):
        return {k: {s: disc_mean(a, grid.transform, *pos[k], rad[s]) for s in STOPS} for k in keys}

    cov = {"forest": discs(hab.astype(np.float32))}
    keys = [k for k in keys if cov["forest"][k]["route"] > 0]
    p_lut = lut[terrain]
    for d in DS:
        cov[f"ha d{d:g}"] = discs(visits(np.ones(grid.shape), hab, d))
        for th in THETAS:
            p = p_lut**th
            p[hab] = 1.0
            cov[f"net t{th:g} d{d:g}"] = discs(visits(p, hab, d))
            del p
        emit(f"  solves at d {d:g} done, {time.time() - t0:.0f} s")
    del p_lut, hab

    def table(period, s, ks, arms, with_metrics=False):
        y = np.array([total(k, period, s) for k in ks])
        eff = np.array([[np.log(len(rr[period][k]))] for k in ks])
        lab = blocks(np.array([starts[k][3] for k in ks]), np.array([starts[k][2] for k in ks]))
        cols = {n: np.column_stack([logged(np.array([cov[c][k][s] for k in ks])) for c in cs]) for n, cs in arms.items()}
        if not with_metrics:
            return gains(y, eff, cols, lab), int((y > 0).sum())
        runs_n = np.exp(eff[:, 0])
        m = {n: metrics(eff, y, x, lab, runs_n) for n, x in cols.items()}
        m["effort only"] = metrics(eff, y, None, lab, runs_n)
        return gains(y, eff, cols, lab), int((y > 0).sum()), m

    # 1. Selection on P0.
    k0 = [k for k in keys if k in rr["P0"]]
    cands = {c: (c,) for c in cov if c != "forest"}
    res0, ndet = table("P0", "route", k0, cands)
    emit(f"\n  P0 {P0} selection: {len(k0)} routes, detections on {ndet}; route response, spatial blocks")
    for c in sorted(res0, key=lambda c: -res0[c][0]):
        emit(f"    {c:18s} {res0[c][0]:+8.1f}   beats effort {res0[c][1]}/{res0[c][2]}")
    net = max((c for c in res0 if c.startswith("net")), key=lambda c: res0[c][0])
    ha = max((c for c in res0 if c.startswith("ha")), key=lambda c: res0[c][0])
    emit(f"  frozen: network {net}, habitat amount {ha}")

    # Per-route table (covariates, runs and counts per period) for reanalysis without solves.
    tab = derived / "_region_east" / f"cov_{sp}{SUFFIX}.csv"
    with tab.open("w", newline="") as fh:
        wr = csv.writer(fh)
        names = list(cov)
        wr.writerow(["route", "lat", "lng"] + [f"runs_{p}" for p in rr] + [f"y_{p}_{s}" for p in rr for s in STOPS]
                    + [f"{c}|{s}" for c in names for s in STOPS])
        for k in keys:
            wr.writerow([k, starts[k][3], starts[k][2]] + [len(rr[p].get(k, [])) for p in rr]
                        + [total(k, p, s) if k in rr[p] else "" for p in rr for s in STOPS]
                        + [cov[c][k][s] for c in names for s in STOPS])

    # 2. Test periods.
    arms = {"forest": ("forest",), "habitat amount": (ha,), "network": (net,), "network + ha": (net, ha),
            "forest + network": ("forest", net)}
    for per, yrs in (("P1", P1), ("P2", P2)):
        ks = [k for k in keys if k in rr[per]]
        for s in STOPS:
            try:
                res, ndet, m = table(per, s, ks, arms, with_metrics=True)
            except Exception as e:
                emit(f"  {per} {s}: FAILED {type(e).__name__}: {e}")
                continue

            def fmt(v):
                return f"D2 {v['D2']:.3f}  rho {v['rho']:.3f}  AUC {v['AUC']:.3f}"

            emit(f"\n  {per} {yrs}, {s} response: {len(ks)} routes, detections on {ndet}; gain over effort only "
                 f"(effort only: {fmt(m['effort only'])})")
            for a in sorted(res, key=lambda a: -res[a][0]):
                emit(f"    {a:18s} {res[a][0]:+8.1f}   beats effort {res[a][1]}/{res[a][2]}   {fmt(m[a])}")
    emit(f"\n{sp} done, {time.time() - t0:.0f} s")


def main() -> None:
    data, derived, bbs = (Path(a).expanduser() for a in sys.argv[1:4])
    species = sys.argv[4].split(",")
    grid = region_grid()
    t0 = time.time()
    terrain = terrain_layer(grid, data, derived / "_region_east" / "terrain.npy")
    print(f"terrain {terrain.shape}, {time.time() - t0:.0f} s", flush=True)
    sp_dir = data / "US-Conform" / "pilwoo"
    first = sorted(p for p in sp_dir.glob("US-*"))[0]
    lut = np.zeros(65536)
    with (first / "transmission_refined_1.csv").open() as f:
        for r in csv.DictReader(f):
            lut[int(r["map_code"])] = float(r["transmission"])
    starts = load_starts(bbs, COUNTRIES)
    rr = {"P0": runs(bbs, P0, COUNTRIES), "P1": runs(bbs, P1, COUNTRIES), "P2": runs(bbs, P2, COUNTRIES)}
    for i, sp in enumerate(species):
        progress(i, len(species), sp)
        lines: list[str] = []
        out = out_path(f"results_new_{sp}{SUFFIX}.txt")
        if out.exists() and f"\n{sp} done" in out.read_text() and "AUC" in out.read_text():  # resumable: skip finished species
            print(f"{sp}: already done, skipped", flush=True)
            continue

        def emit(s: str) -> None:
            print(s, flush=True)
            lines.append(s)
            out.write_text("\n".join(lines) + "\n")

        try:
            run_species(sp, data, derived, bbs, grid, terrain, lut, starts, rr, emit)
        except Exception as e:  # keep going with the next species
            emit(f"{sp}: FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
    progress(1, 1, "done")
