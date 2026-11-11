"""Continental connectivity for one species: one Albers grid over its whole eBird range.

Usage: ``uv run python -u exp_continental.py <data dir> <derived dir> <bbs dir> <species>``, where
``<data dir>`` holds ``US-Conform`` and ``terrain_inputs``. Output: results_continental_<species>.txt
and ``<derived>/<species>/continental/{habitat,pick,ha}.tif``.

1. Grid: Albers (EPSG:5070), 300 m, over the bounding box of the species' range map (first
   feature of ``range``), which for Pileated Woodpecker covers the US and southern Canada. Land
   cover and habitat follow EcoScape's rule (``ecoqs.grid.build_layers``).
2. Solve the killed network at the frozen eBird pick and for habitat amount, tile by tile. A tile
   of ``TILE`` pixels is solved with a halo of ``HALO`` pixels and only its core is kept. This is
   exact up to ``(1 - q)^HALO / q`` per pixel: visits are ``psi = sum_t (alpha P A)^t h``, the rows
   of ``alpha P A`` sum to at most ``1 - q``, and a walk that reaches outside the halo and returns to
   the core has at least ``HALO`` steps, so cutting the halo changes only terms with ``t >= HALO``.
   A numerical check against a doubled halo is reported.
3. eBird (EcoScape's per-state cells, US only): agreement and scores, continental vs per-state.
4. BBS, US and Canada. The 1999 route paths cover the US only, so every route gets a path-free
   covariate, the mean over a disc of ``DISC_KM`` around its start point (routes are 39.4 km).
   US routes also get the usual path covariate, against the per-state surfaces. Scores: spatial
   blocks over all routes, and a transfer test that fits on US routes and predicts Canada.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
import torch
from affine import Affine
from rasterio.warp import transform, transform_geom

from ecoqs.out import out_path
from ecoqs.arm_b import cell_averages
from ecoqs.bbs import load_routes, load_starts, runs, stop_counts
from ecoqs.grid import ALBERS, HABITAT_CODES, Grid, build_layers, read_range
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged
from exp_ab_select import score
from exp_bbs import AOU, FROZEN, YEARS, blocks, state_surfaces, window_mean
from exp_nl_species import report

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "mps" else torch.float64
RES = 300.0
TILE = 4096
HALO = 128
DISC_KM = 20.0
PROVINCES = {4: "CA-AB", 11: "CA-BC", 43: "CA-NT", 45: "CA-MB", 56: "CA-NB", 57: "CA-NL", 62: "CA-NU",
             65: "CA-NS", 68: "CA-ON", 75: "CA-PE", 76: "CA-QC", 79: "CA-SK", 93: "CA-YT"}


def visits(p: np.ndarray, habitat: np.ndarray, d: float) -> np.ndarray:
    op = StencilOperator(p, 1.5 / d**2, device=DEVICE, dtype=DTYPE)
    phi, _ = conjugate_gradient(op, habitat.astype(float), rtol=1e-6)
    return (p * phi).astype(np.float32)


def sub_grid(grid: Grid, r0: int, c0: int, h: int, w: int) -> Grid:
    t = grid.transform
    return Grid(grid.crs, Affine(t.a, 0, t.c + c0 * t.a, 0, t.e, t.f + r0 * t.e), (h, w))


def solve_window(grid, r0, c0, h, w, halo, ctx):
    """Pick and habitat-amount visits on rows ``r0:r0+h``, cols ``c0:c0+w``, solved with ``halo``."""
    H, W = grid.shape
    a0, b0 = max(r0 - halo, 0), max(c0 - halo, 0)
    a1, b1 = min(r0 + h + halo, H), min(c0 + w + halo, W)
    g = sub_grid(grid, a0, b0, a1 - a0, b1 - b0)
    terrain, habitat = build_layers(g, ctx["landcover"], None, ctx["codes"], range_geom=ctx["geom"], exact=True)
    hab = habitat > 0
    core = (slice(r0 - a0, r0 - a0 + h), slice(c0 - b0, c0 - b0 + w))
    if not hab.any():
        z = np.zeros((h, w), np.float32)
        return habitat[core], z, z
    p = ctx["lut"][terrain] ** ctx["theta"]
    p[hab] = 1.0
    pick = visits(p, hab, ctx["d"])
    ha = visits(np.ones(p.shape), hab, ctx["d_ha"])  # habitat amount: p = 1, as per state
    return habitat[core], pick[core], ha[core]


def disc_mean(a: np.ndarray, aff, x: float, y: float, radius_px: float) -> float:
    col, row = ~aff * (x, y)
    i, j, r = int(row), int(col), int(np.ceil(radius_px))
    if i < 0 or j < 0 or i >= a.shape[0] or j >= a.shape[1]:
        return np.nan
    i0, i1, j0, j1 = max(i - r, 0), min(i + r + 1, a.shape[0]), max(j - r, 0), min(j + r + 1, a.shape[1])
    ii, jj = np.mgrid[i0:i1, j0:j1]
    m = (ii + 0.5 - row) ** 2 + (jj + 0.5 - col) ** 2 <= radius_px**2
    return float(a[i0:i1, j0:j1][m].mean())


def main() -> None:
    data, derived, bbs = (Path(a).expanduser() for a in sys.argv[1:4])
    species = sys.argv[4]
    tiger = data / "terrain_inputs" / "tl_2023_us_state" / "tl_2023_us_state.shp"
    out_path = out_path(f"results_continental_{species}.txt")
    odir = derived / species / "continental"
    odir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    (theta, d), d_ha = FROZEN[species]
    sp_dir = data / "US-Conform" / species
    states = sorted(p.name[3:] for p in sp_dir.glob("US-*")
                    if (p / "Output" / ECOSCAPE_DIR / "observations.csv").exists())
    geom = transform_geom("EPSG:4326", ALBERS, read_range(sp_dir / "range_map_2022.gpkg"))
    shp = shapely.geometry.shape(geom)
    left, bottom, right, top = shp.bounds
    left, bottom = np.floor(left / RES) * RES, np.floor(bottom / RES) * RES
    W, H = int(np.ceil((right - left) / RES)), int(np.ceil((top - bottom) / RES))
    grid = Grid(ALBERS, Affine(RES, 0, left, 0, -RES, bottom + H * RES), (H, W))
    q = 1.5 / d**2
    emit(f"# {species}: continental Albers grid {H}x{W} = {H * W / 1e6:.0f}M px over the range bbox; "
         f"pick theta {theta:g}, d {d:g}; habitat amount d {d_ha:g}")
    emit(f"  tiles {TILE} px with halo {HALO} px: truncation bound (1-q)^HALO/q = "
         f"{(1 - q) ** HALO / q:.1e} per pixel (q = {q:.4f}; sources h <= 1)")

    with (sp_dir / f"US-{states[0]}" / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    lut = np.zeros(65536)
    for code, value in table.items():
        lut[code] = value
    ctx = {"landcover": data / "terrain_inputs" / "iucn_habitatclassification_composite_lvl2_ver004.tif",
           "codes": HABITAT_CODES[species], "geom": geom, "lut": lut, "theta": theta, "d": d, "d_ha": d_ha}

    habitat = np.zeros((H, W), np.uint8)
    pick = np.zeros((H, W), np.float32)
    ha = np.zeros((H, W), np.float32)
    tiles = [(r, c) for r in range(0, H, TILE) for c in range(0, W, TILE)]
    solved = 0
    cached = all((odir / f"{n}.tif").exists() for n in ("habitat", "pick", "ha"))
    if cached:  # reuse a previous run's rasters (delete them to re-solve)
        for n, a in (("habitat", habitat), ("pick", pick), ("ha", ha)):
            with rasterio.open(odir / f"{n}.tif") as src:
                a[:] = src.read(1)
        emit("  rasters reused from a previous run")
    for k, (r0, c0) in enumerate([] if cached else tiles):
        h, w = min(TILE, H - r0), min(TILE, W - c0)
        g = sub_grid(grid, r0 - HALO, c0 - HALO, h + 2 * HALO, w + 2 * HALO)
        box = shapely.box(g.transform.c, g.transform.f + g.shape[0] * g.transform.e,
                          g.transform.c + g.shape[1] * g.transform.a, g.transform.f)
        if not shp.intersects(box):
            continue
        hb, pk, hv = solve_window(grid, r0, c0, h, w, HALO, ctx)
        habitat[r0:r0 + h, c0:c0 + w], pick[r0:r0 + h, c0:c0 + w], ha[r0:r0 + h, c0:c0 + w] = hb, pk, hv
        solved += 1
        emit(f"  tile {k + 1}/{len(tiles)} ({r0},{c0}): {int(hb.sum())} habitat px, {time.time() - t0:.0f} s")
    emit(f"  {solved} tiles solved; {int(habitat.sum())} habitat px ({habitat.mean():.3f} of the grid), "
         f"{time.time() - t0:.0f} s")

    # Halo check: re-solve the core of the tile with most habitat using twice the halo.
    best = max(((r, c) for r, c in tiles), key=lambda rc: int(habitat[rc[0]:rc[0] + TILE, rc[1]:rc[1] + TILE].sum()))
    r0, c0 = best
    h, w = min(TILE, H - r0), min(TILE, W - c0)
    _, pk2, _ = solve_window(grid, r0, c0, h, w, 2 * HALO, ctx)
    pk1 = pick[r0:r0 + h, c0:c0 + w]
    emit(f"  halo check on tile ({r0},{c0}): max |pick(halo {HALO}) - pick(halo {2 * HALO})| = "
         f"{np.abs(pk1 - pk2).max():.2e} (max pick {pk1.max():.3f}; float32, CG rtol 1e-6)")

    for name, a in [] if cached else (("habitat", habitat), ("pick", pick), ("ha", ha)):
        with rasterio.open(odir / f"{name}.tif", "w", driver="GTiff", height=H, width=W, count=1,
                           dtype=a.dtype, crs=grid.crs, transform=grid.transform, compress="lzw",
                           tiled=True, BIGTIFF="YES") as dst:
            dst.write(a, 1)
    emit(f"  rasters written to {odir}, {time.time() - t0:.0f} s")

    # eBird cells (US states with EcoScape outputs).
    for st in states:
        rows = list(read_csv(sp_dir / f"US-{st}" / "Output" / ECOSCAPE_DIR / "observations.csv").values())
        cells = cell_averages(rows, {"a": pick, "b": ha}, habitat, grid.transform, grid.crs)
        with (derived / species / f"US-{st}" / "arm_cont.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["Square", "pick", "pick_in_hab", "ha", "ha_in_hab"])
            for sq, v in cells.items():
                wr.writerow([sq, v["a"], v["a_in_hab"], v["b"], v["b_in_hab"]])
    pick_file = f"arm_b_t{theta:g}_d{d:g}" if theta != 1.0 else f"arm_b_d{d:g}"
    cells = load_species(data / "US-Conform", species, derived=derived,
                         arm_b_files=(pick_file + ".csv", f"arm_b_t0_d{d_ha:g}.csv", "arm_cont.csv"))
    c = cells.covariates
    per_pick, per_ha = c[f"{pick_file}:visits"], c[f"arm_b_t0_d{d_ha:g}:visits"]
    co_pick, co_ha = c["arm_cont:pick"], c["arm_cont:ha"]
    r = np.corrcoef(np.log(per_pick + 1e-9), np.log(co_pick + 1e-9))[0, 1]
    emit(f"\neBird cells: {len(cells.counts)} in {len(states)} states; continental vs per-state pick: "
         f"corr(log) {r:.4f}, median ratio {np.median(co_pick / np.maximum(per_pick, 1e-12)):.4f}")
    e_arms = {"EcoScape": logged(c["ecoscape"])[:, None],
              "per-state pick": logged(per_pick)[:, None],
              "continental pick": logged(co_pick)[:, None],
              "per-state pick + habitat amount": np.column_stack([logged(per_pick), logged(per_ha)]),
              "continental pick + habitat amount": np.column_stack([logged(co_pick), logged(co_ha)])}
    report(emit, "eBird cells", cells.counts, cells.effort, e_arms,
           {"spatial blocks": block_folds(cells), "states": np.array(cells.state)})

    # BBS: every US and Canadian route with acceptable runs.
    starts = load_starts(bbs)
    route_runs = runs(bbs, YEARS, countries=("840", "124"))
    counts = stop_counts(bbs, AOU[species], {i for v in route_runs.values() for i in v})
    radius = DISC_KM * 1000.0 / RES
    keys = [k for k in starts if k in route_runs]
    xs, ys = transform("EPSG:4326", grid.crs, [starts[k][2] for k in keys], [starts[k][3] for k in keys])
    disc = {k: {n: disc_mean(a, grid.transform, x, y, radius) for n, a in
                (("pick", pick), ("ha", ha), ("hab", habitat))} for k, x, y in zip(keys, xs, ys)}
    keep = [k for k in keys if np.isfinite(disc[k]["hab"]) and disc[k]["hab"] > 0]
    country = np.array([starts[k][0] for k in keep])
    y = np.array([np.sum([counts.get(i, np.zeros(50)) for i in route_runs[k]]) for k in keep])
    effort = np.array([[np.log(len(route_runs[k]))] for k in keep])
    lat = np.array([starts[k][3] for k in keep])
    lng = np.array([starts[k][2] for k in keep])
    emit(f"\nBBS ({YEARS[0]}-{YEARS[1]}), disc of {DISC_KM:g} km at the start point: {len(keep)} routes with "
         f"habitat in the disc ({int((country == '840').sum())} US, {int((country == '124').sum())} Canada); "
         f"Pileated detected on {int((y[country == '124'] > 0).sum())} Canadian routes")
    dp, dh = (np.array([disc[k][n] for k in keep]) for n in ("pick", "ha"))
    d_arms = {"continental pick": logged(dp)[:, None],
              "continental habitat amount": logged(dh)[:, None],
              "continental pick + habitat amount": np.column_stack([logged(dp), logged(dh)])}
    region = np.array([PROVINCES.get(starts[k][1], f"US{starts[k][1]}") for k in keep])
    report(emit, "BBS, all routes (disc covariate)", y, effort, d_arms,
           {"spatial blocks": blocks(lat, lng), "states/provinces": region},
           ref="continental habitat amount")
    us, ca = country == "840", country == "124"
    if ca.sum() >= 20:
        emit(f"  transfer: fit on {int(us.sum())} US routes, predict {int(ca.sum())} Canadian routes "
             "(held-out log-lik gain over effort only)")
        base = score(effort, y, None, us, ca)[0]
        for n, x in d_arms.items():
            emit(f"    {n:40s} {score(effort, y, x, us, ca)[0] - base:+8.1f}")
        emit(f"  Canada only, spatial blocks within Canada:")
        sub = np.flatnonzero(ca)
        report(emit, "BBS, Canadian routes", y[sub], effort[sub], {n: x[sub] for n, x in d_arms.items()},
               {"spatial blocks": blocks(lat[sub], lng[sub])}, ref="continental habitat amount")

    # US routes with paths: continental vs per-state, as in exp_grid_single.
    routes = [r for r in load_routes(bbs, tiger) if r.rteno in route_runs and r.state[3:] in states]
    rows_b = []
    t_states = time.time()
    for st in states:
        mine = [r for r in routes if r.state == f"US-{st}"]
        if not mine:
            continue
        base_s, habitat_s, aff_s, crs_s = state_surfaces(sp_dir / f"US-{st}", species)
        for r in mine:
            ok = ~np.isnan(r.stops[:, 0])
            per = {}
            xs_s, ys_s = transform("EPSG:4326", crs_s, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, src in (("EcoScape", "EcoScape"), ("per-state pick", "network eBird pick"),
                              ("per-state habitat amount", "habitat amount")):
                a, aff = base_s[src]
                v = np.full(50, np.nan)
                v[ok] = window_mean(a, aff, xs_s, ys_s)
                per[name] = v
            xs_g, ys_g = transform("EPSG:4326", grid.crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, a in (("continental pick", pick), ("continental habitat amount", ha)):
                v = np.full(50, np.nan)
                v[ok] = window_mean(a, grid.transform, xs_g, ys_g)
                per[name] = v
            hv = np.full(50, np.nan)
            hv[ok] = window_mean(habitat_s.astype(float), aff_s, xs_s, ys_s)
            tot = np.sum([counts.get(i, np.zeros(50)) for i in route_runs[r.rteno]], axis=0)
            rows_b.append((r, f"US-{st}", len(route_runs[r.rteno]), tot, per, hv))
    emit(f"\n  per-state surfaces for {len(states)} states, {time.time() - t_states:.0f} s")
    kp = []
    for r, st, n, tot, per, hv in rows_b:
        valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
        if valid.sum() >= 40 and np.nanmax(hv[valid]) > 0:
            kp.append((r, st, n, tot, per, valid))
    yb = np.array([k[3][k[5]].sum() for k in kp])
    eb = np.array([[np.log(k[2]), np.log(k[5].sum())] for k in kp])

    def cov(name):
        return np.array([np.nanmean(k[4][name][k[5]]) for k in kp])

    arms = {"EcoScape": logged(cov("EcoScape"))[:, None],
            "per-state pick": logged(cov("per-state pick"))[:, None],
            "continental pick": logged(cov("continental pick"))[:, None],
            "per-state pick + habitat amount": np.column_stack(
                [logged(cov("per-state pick")), logged(cov("per-state habitat amount"))]),
            "continental pick + habitat amount": np.column_stack(
                [logged(cov("continental pick")), logged(cov("continental habitat amount"))])}
    emit(f"BBS, US routes with 1999 paths: {len(kp)} routes kept")
    report(emit, "BBS US routes along paths (configurations frozen from eBird)", yb, eb, arms,
           {"spatial blocks": blocks(np.array([k[0].lat for k in kp]), np.array([k[0].lng for k in kp])),
            "states": np.array([k[1] for k in kp])})
    emit(f"\nTotal time {time.time() - t0:.0f} s.")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
