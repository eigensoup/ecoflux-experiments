"""Single-grid connectivity across all of a species' states, against EcoScape's per-state rasters.

Usage: ``uv run python -u exp_grid_single.py <data dir> <derived dir> <bbs dir> <species> [ox,oy]``,
where ``<data dir>`` holds ``US-Conform`` and ``terrain_inputs``, and ``ox,oy`` shifts the grid
origin by that fraction of a pixel (a control for resampling noise). Output:
results_grid_<species>[_<ox>_<oy>].txt.

1. Build land cover and habitat on one Albers (EPSG:5070) 300 m grid over the union of the
   species' states plus 100 km (``ecoqs.grid``; the rule reproduces every published per-state
   layer exactly, ``results_grid_reproduce.txt``).
2. Solve the killed network once on that grid at the frozen eBird pick ``(theta, d)``, and for
   habitat amount at its frozen ``d`` (``exp_bbs.FROZEN``). Distances in pixels are unchanged:
   both grids have 300 m ground pixels.
3. Write eBird cell tables (``arm_grid_*.csv``) and score on eBird cells and BBS routes against
   the per-state solves of the same models and against EcoScape's published maps.
4. Split eBird cells by ground distance to the nearest other study state, where single-grid and
   per-state values can differ, and report agreement and scores in each band.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
import torch
from rasterio.warp import transform, transform_geom

from ecoqs.out import out_path
from ecoqs.arm_b import cell_averages
from ecoqs.bbs import load_routes, runs, stop_counts
from affine import Affine

from ecoqs.grid import HABITAT_CODES, STATES, Grid, build_layers, state_shapes, union_grid, write
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged
from exp_bbs import AOU, FROZEN, YEARS, blocks, state_surfaces, window_mean
from exp_nl_species import heldout, report

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "mps" else torch.float64
BANDS = (0.0, 5.0, 25.0, np.inf)  # km to the nearest other study state


def visits(p: np.ndarray, habitat: np.ndarray, d: float) -> np.ndarray:
    op = StencilOperator(p, 1.5 / d**2, device=DEVICE, dtype=DTYPE)
    phi, _ = conjugate_gradient(op, habitat.astype(float), rtol=1e-5)
    return p * phi


def main() -> None:
    data, derived, bbs = (Path(a).expanduser() for a in sys.argv[1:4])
    species = sys.argv[4]
    ox, oy = (float(v) for v in sys.argv[5].split(",")) if len(sys.argv) > 5 else (0.0, 0.0)
    tag = "" if (ox, oy) == (0.0, 0.0) else f"_{ox:g}_{oy:g}"
    tiger = data / "terrain_inputs" / "tl_2023_us_state" / "tl_2023_us_state.shp"
    out_path = out_path(f"results_grid_{species}{tag}.txt")
    lines: list[str] = []

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    states = STATES[species]
    (theta, d), d_ha = FROZEN[species]
    grid = union_grid(tiger, states)
    if tag:
        tr = grid.transform
        grid = Grid(grid.crs, Affine(tr.a, 0, tr.c + ox * tr.a, 0, tr.e, tr.f + oy * tr.e), grid.shape)
    emit(f"# {species}: single Albers grid {grid.shape[0]}x{grid.shape[1]} = "
         f"{grid.shape[0] * grid.shape[1] / 1e6:.1f}M px over {', '.join(states)}; "
         f"pick theta {theta:g}, d {d:g}; habitat amount d {d_ha:g}")
    landcover = data / "terrain_inputs" / "iucn_habitatclassification_composite_lvl2_ver004.tif"
    terrain, habitat = build_layers(grid, landcover, data / "US-Conform" / species / "range_map_2022.gpkg",
                                    HABITAT_CODES[species])
    gdir = derived / species / f"grid{tag}"
    write(gdir / "terrain.tif", terrain, grid)
    write(gdir / "habitat.tif", habitat, grid)
    emit(f"  layers built: {int(habitat.sum())} habitat px, {time.time() - t0:.0f} s")

    sd0 = data / "US-Conform" / species / f"US-{states[0]}"
    with (sd0 / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    lut = np.zeros(max(int(terrain.max()), max(table)) + 1)
    for code, value in table.items():
        lut[code] = value
    hab = habitat > 0
    p_pick = lut[terrain] ** theta
    p_pick[hab] = 1.0
    g_pick = visits(p_pick, hab, d)
    emit(f"  pick solved, {time.time() - t0:.0f} s")
    g_ha = visits(np.ones(grid.shape), hab, d_ha)  # habitat amount: p = 1 everywhere
    emit(f"  habitat amount solved, {time.time() - t0:.0f} s")
    surfaces = {"grid pick": g_pick, "grid habitat amount": g_ha}

    # eBird tables per state from the single grid.
    for st in states:
        rows = list(read_csv(data / "US-Conform" / species / f"US-{st}" / "Output" / ECOSCAPE_DIR /
                             "observations.csv").values())
        cells = cell_averages(rows, {"a": g_pick, "b": g_ha}, habitat, grid.transform, grid.crs)
        with (derived / species / f"US-{st}" / f"arm_grid{tag}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Square", "pick", "pick_in_hab", "ha", "ha_in_hab"])
            for sq, v in cells.items():
                w.writerow([sq, v["a"], v["a_in_hab"], v["b"], v["b_in_hab"]])

    # Distance from each eBird cell to the nearest other study state (km).
    shapes = state_shapes(tiger)
    polys = {s: shapely.geometry.shape(transform_geom("EPSG:4326", grid.crs, shapes[s])) for s in states}
    pick_file = f"arm_b_t{theta:g}_d{d:g}" if theta != 1.0 else f"arm_b_d{d:g}"
    cells = load_species(data / "US-Conform", species, derived=derived,
                         arm_b_files=(pick_file + ".csv", f"arm_b_t0_d{d_ha:g}.csv", f"arm_grid{tag}.csv"))
    xs, ys = transform("EPSG:4326", grid.crs, list(cells.lng), list(cells.lat))
    others = {s: shapely.union_all([polys[o] for o in states if o != s]) for s in states}
    dist = np.array([others[st[3:]].distance(shapely.Point(x, y)) / 1000.0
                     for st, x, y in zip(cells.state, xs, ys)])
    c = cells.covariates
    per_pick, per_ha = c[f"{pick_file}:visits"], c[f"arm_b_t0_d{d_ha:g}:visits"]
    gr_pick, gr_ha = c[f"arm_grid{tag}:pick"], c[f"arm_grid{tag}:ha"]
    emit(f"\neBird cells: {len(cells.counts)} ({len(set(cells.square))} distinct squares)")
    emit("  agreement of single-grid and per-state covariates, by distance to the nearest other study state:")
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.sum() < 5:
            continue
        r_pick = np.corrcoef(np.log(per_pick[m] + 1e-9), np.log(gr_pick[m] + 1e-9))[0, 1]
        ratio = np.median(gr_pick[m] / np.maximum(per_pick[m], 1e-12))
        emit(f"    {lo:>4g}-{hi:<4g} km: {int(m.sum()):>5} cells   pick: corr(log) {r_pick:.4f}, "
             f"median ratio grid/per-state {ratio:.4f}")

    e_arms = {"EcoScape": logged(c["ecoscape"])[:, None],
              "per-state pick": logged(per_pick)[:, None],
              "single-grid pick": logged(gr_pick)[:, None],
              "per-state pick + habitat amount": np.column_stack([logged(per_pick), logged(per_ha)]),
              "single-grid pick + habitat amount": np.column_stack([logged(gr_pick), logged(gr_ha)])}
    report(emit, "eBird cells (picks made here; the comparison is per-state vs single grid)",
           cells.counts, cells.effort, e_arms,
           {"spatial blocks": block_folds(cells), "states": np.array(cells.state)})
    near = dist < BANDS[2]
    if near.sum() >= 50:
        sub = np.flatnonzero(near)
        lab = block_folds(cells)[sub]
        emit(f"  eBird cells within {BANDS[2]:g} km of another study state: {len(sub)}")
        for name in ("per-state pick", "single-grid pick"):
            x = e_arms[name][sub]
            g = heldout(cells.effort[sub], cells.counts[sub], x, lab).sum() - \
                heldout(cells.effort[sub], cells.counts[sub], None, lab).sum()
            emit(f"    {name:20s} {g:+8.1f}")

    # BBS routes.
    routes = load_routes(bbs, tiger)
    route_runs = runs(bbs, YEARS)
    counts = stop_counts(bbs, AOU[species], {r for v in route_runs.values() for r in v})
    rows_b = []
    for st in states:
        sd = data / "US-Conform" / species / f"US-{st}"
        mine = [r for r in routes if r.state == f"US-{st}" and r.rteno in route_runs]
        if not mine:
            continue
        base, habitat_s, aff_s, crs_s = state_surfaces(sd, species)
        for r in mine:
            ok = ~np.isnan(r.stops[:, 0])
            per = {}
            xs_s, ys_s = transform("EPSG:4326", crs_s, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, src in (("EcoScape", "EcoScape"), ("per-state pick", "network eBird pick"),
                              ("per-state habitat amount", "habitat amount")):
                a, aff = base[src]
                v = np.full(50, np.nan)
                v[ok] = window_mean(a, aff, xs_s, ys_s)
                per[name] = v
            xs_g, ys_g = transform("EPSG:4326", grid.crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, a in surfaces.items():
                v = np.full(50, np.nan)
                v[ok] = window_mean(a, grid.transform, xs_g, ys_g)
                per[name] = v
            hv = np.full(50, np.nan)
            hv[ok] = window_mean(habitat_s.astype(float), aff_s, xs_s, ys_s)
            ids = route_runs[r.rteno]
            tot = np.sum([counts.get(i, np.zeros(50)) for i in ids], axis=0)
            rows_b.append((r, f"US-{st}", len(ids), tot, per, hv))
        emit(f"  BBS {st}: {len(mine)} routes, {time.time() - t0:.0f} s")
    keep = []
    for r, st, n, tot, per, hv in rows_b:
        valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
        if valid.sum() >= 40 and np.nanmax(hv[valid]) > 0:
            keep.append((r, st, n, tot, per, valid))
    y = np.array([k[3][k[5]].sum() for k in keep])
    effort = np.array([[np.log(k[2]), np.log(k[5].sum())] for k in keep])

    def cov(name):
        return np.array([np.nanmean(k[4][name][k[5]]) for k in keep])

    arms = {"EcoScape": logged(cov("EcoScape"))[:, None],
            "per-state pick": logged(cov("per-state pick"))[:, None],
            "single-grid pick": logged(cov("grid pick"))[:, None],
            "per-state pick + habitat amount": np.column_stack(
                [logged(cov("per-state pick")), logged(cov("per-state habitat amount"))]),
            "single-grid pick + habitat amount": np.column_stack(
                [logged(cov("grid pick")), logged(cov("grid habitat amount"))])}
    lat = np.array([k[0].lat for k in keep])
    lng = np.array([k[0].lng for k in keep])
    schemes = {"spatial blocks": blocks(lat, lng)}
    st_lab = np.array([k[1] for k in keep])
    if len(set(st_lab)) >= 3:
        schemes["states"] = st_lab
    emit(f"\nBBS: {len(keep)} routes kept")
    report(emit, "BBS routes (configurations frozen from eBird)", y, effort, arms, schemes)
    emit(f"\nTotal time {time.time() - t0:.0f} s.")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
