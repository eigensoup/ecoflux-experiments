"""The continental experiment: every species on one continental grid, scored on every dataset.

Usage: ``uv run python -u exp_continent.py <data dir> <derived dir> <bbs dir> [species,...]``, where
``<data dir>`` holds ``US-Conform`` and ``terrain_inputs``. Output: results_continent.txt (summary
table) and results_continent_<species>.txt (details); rasters in
``<derived>/<species>/continent/{habitat,pick,ha}.tif`` (reused when present).

Grid (per species). Albers (EPSG:5070), 300 m, over the bounding box of the species' eBird range
clipped to ``CLIP`` (north of 24 N, east of 141 W: the US, Canada, northern Mexico and the Alaska
panhandle, where the validation data are), plus EcoScape's 100 km padding. Habitat and land cover
follow EcoScape's rule, resampled exactly (``build_layers(exact=True)``), so each pixel's value
depends only on the pixel and tiles agree on overlaps.

Solve. The killed network at the frozen eBird pick ``(theta, d)`` and habitat amount at ``d_ha``
(``exp_bbs.FROZEN``). Tiles of ``TILE`` px with a halo ``H`` chosen so that the truncation bound
``(1 - q)^H / q`` is below ``EPS`` (``q = 1.5 / d^2``; the proof is in exp_continental.py). When
that halo exceeds ``TILE / 2`` (long dispersal), the grid is solved whole.

Datasets (each scored by held-out NB log-likelihood gain over effort only):

* ``eBird``: EcoScape's eBird cells (US states with EcoScape outputs), spatial blocks and states.
* ``BBS path``: US routes along their 1999 paths (3 x 3 window per stop), spatial blocks and
  states; the only dataset with per-state and EcoScape arms besides eBird.
* ``BBS start``: stops 1-5 of every US and Canadian route against a disc of ``START_KM`` at the
  published start point. Stops are 0.8 km apart, so stops 1-5 lie in that disc whatever the
  route's direction; this is the sharpest covariate that needs no path.
* ``BBS route``: all 50 stops against a disc of ``ROUTE_KM`` (routes are 39.4 km long).
* ``BBS start/route, US -> Canada``: fit on US routes, predict Canadian routes.
* ``BBS start/route, Canada``: spatial blocks within Canada.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
from affine import Affine
from rasterio.warp import transform, transform_geom

from ecoqs.out import out_path
from ecoqs.arm_b import cell_averages
from ecoqs.bbs import load_routes, load_starts, runs, stop_counts
from ecoqs.grid import ALBERS, HABITAT_CODES, PADDING, Grid, read_range
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged
from exp_ab_select import score
from exp_bbs import AOU, FROZEN, YEARS, blocks, state_surfaces, window_mean
from exp_continental import disc_mean, solve_window, sub_grid
from exp_nl_species import heldout

RES = 300.0
TILE = 4096
EPS = 1e-8
CLIP = (-141.0, 24.0, -50.0, 72.0)
START_KM, ROUTE_KM = 3.5, 20.0
SPECIES = ("acowoo", "stejay", "pilwoo")
ARMS = ("EcoScape", "per-state pick", "per-state pick + ha", "continental pick", "continental ha",
        "continental pick + ha")


def gains(y, effort, arms: dict[str, np.ndarray], labels) -> dict[str, tuple[float, int, int]]:
    """Held-out gain over effort only, folds beating effort, number of folds; per arm."""
    base = heldout(effort, y, None, labels)
    out = {}
    for name, x in arms.items():
        h = heldout(effort, y, x, labels)
        out[name] = (float(h.sum() - base.sum()), int((h > base).sum()), len(base))
    return out


def build_rasters(species, data, odir, emit, t0):
    (theta, d), d_ha = FROZEN[species]
    sp_dir = data / "US-Conform" / species
    rng = shapely.geometry.shape(read_range(sp_dir / "range_map_2022.gpkg"))
    clipped = rng.intersection(shapely.box(*CLIP))
    cl = shapely.geometry.shape(transform_geom("EPSG:4326", ALBERS, shapely.geometry.mapping(clipped)))
    geom = transform_geom("EPSG:4326", ALBERS, shapely.geometry.mapping(rng))
    left, bottom, right, top = cl.bounds
    left, bottom = np.floor((left - PADDING) / RES) * RES, np.floor((bottom - PADDING) / RES) * RES
    W, H = int(np.ceil((right + PADDING - left) / RES)), int(np.ceil((top + PADDING - bottom) / RES))
    grid = Grid(ALBERS, Affine(RES, 0, left, 0, -RES, bottom + H * RES), (H, W))
    q = min(1.5 / d**2, 1.5 / d_ha**2)
    halo = int(np.ceil(np.log(EPS * q) / np.log(1 - q)))
    whole = halo > TILE // 2
    emit(f"# {species}: Albers grid {H}x{W} = {H * W / 1e6:.0f}M px (range clipped to {CLIP}, +100 km); "
         f"pick theta {theta:g}, d {d:g}; habitat amount d {d_ha:g}")
    emit(f"  halo for (1-q)^H/q < {EPS:g}: {halo} px -> "
         + ("solved whole" if whole else f"tiles of {TILE} px with halo {halo}"))
    names = ("habitat", "pick", "ha")
    if all((odir / f"{n}.tif").exists() for n in names):
        out = []
        for n in names:
            with rasterio.open(odir / f"{n}.tif") as src:
                out.append(src.read(1))
        emit("  rasters reused from a previous run")
        return grid, *out
    with (sp_dir / f"US-{sorted(p.name[3:] for p in sp_dir.glob('US-*'))[0]}" / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    lut = np.zeros(65536)
    for code, value in table.items():
        lut[code] = value
    ctx = {"landcover": data / "terrain_inputs" / "iucn_habitatclassification_composite_lvl2_ver004.tif",
           "codes": HABITAT_CODES[species], "geom": geom, "lut": lut, "theta": theta, "d": d, "d_ha": d_ha}
    if whole:
        habitat, pick, ha = solve_window(grid, 0, 0, H, W, 0, ctx)
    else:
        habitat = np.zeros((H, W), np.uint8)
        pick, ha = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        shp = shapely.geometry.shape(geom)
        tiles = [(r, c) for r in range(0, H, TILE) for c in range(0, W, TILE)]
        for k, (r0, c0) in enumerate(tiles):
            h, w = min(TILE, H - r0), min(TILE, W - c0)
            g = sub_grid(grid, r0 - halo, c0 - halo, h + 2 * halo, w + 2 * halo)
            box = shapely.box(g.transform.c, g.transform.f + g.shape[0] * g.transform.e,
                              g.transform.c + g.shape[1] * g.transform.a, g.transform.f)
            if not shp.intersects(box):
                continue
            sl = (slice(r0, r0 + h), slice(c0, c0 + w))
            habitat[sl], pick[sl], ha[sl] = solve_window(grid, r0, c0, h, w, halo, ctx)
            emit(f"  tile {k + 1}/{len(tiles)}: {int(habitat[sl].sum())} habitat px, {time.time() - t0:.0f} s")
        r0, c0 = max(tiles, key=lambda rc: int(habitat[rc[0]:rc[0] + TILE, rc[1]:rc[1] + TILE].sum()))
        h, w = min(TILE, H - r0), min(TILE, W - c0)
        _, pk2, _ = solve_window(grid, r0, c0, h, w, 2 * halo, ctx)
        emit(f"  halo check on the tile with most habitat: max |pick(halo {halo}) - pick(halo {2 * halo})| = "
             f"{np.abs(pick[r0:r0 + h, c0:c0 + w] - pk2).max():.2e} (max pick {pick.max():.3f}; float32 CG)")
    emit(f"  solved: {int(habitat.sum())} habitat px, {time.time() - t0:.0f} s")
    odir.mkdir(parents=True, exist_ok=True)
    for n, a in zip(names, (habitat, pick, ha)):
        with rasterio.open(odir / f"{n}.tif", "w", driver="GTiff", height=H, width=W, count=1, dtype=a.dtype,
                           crs=grid.crs, transform=grid.transform, compress="lzw", tiled=True,
                           BIGTIFF="YES") as dst:
            dst.write(a, 1)
    return grid, habitat, pick, ha


def run_species(species, data, derived, bbs, tiger, emit, table):
    t0 = time.time()
    (theta, d), d_ha = FROZEN[species]
    sp_dir = data / "US-Conform" / species
    states = sorted(p.name[3:] for p in sp_dir.glob("US-*")
                    if (p / "Output" / ECOSCAPE_DIR / "observations.csv").exists())
    grid, habitat, pick, ha = build_rasters(species, data, derived / species / "continent", emit, t0)

    def put(dataset, scheme, res):
        for arm, v in res.items():
            table[(species, dataset, scheme, arm)] = v
        emit(f"  {dataset} [{scheme}, {next(iter(res.values()))[2]} folds]")
        for arm in sorted(res, key=lambda a: -res[a][0]):
            g, b, n = res[arm]
            emit(f"    {arm:24s} {g:+8.1f}   beats effort {b}/{n}")

    # eBird cells.
    for st in states:
        rows = list(read_csv(sp_dir / f"US-{st}" / "Output" / ECOSCAPE_DIR / "observations.csv").values())
        cells = cell_averages(rows, {"a": pick, "b": ha}, habitat, grid.transform, grid.crs)
        with (derived / species / f"US-{st}" / "arm_continent.csv").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["Square", "pick", "pick_in_hab", "ha", "ha_in_hab"])
            for sq, v in cells.items():
                wr.writerow([sq, v["a"], v["a_in_hab"], v["b"], v["b_in_hab"]])
    pick_file = f"arm_b_t{theta:g}_d{d:g}" if theta != 1.0 else f"arm_b_d{d:g}"
    cells = load_species(data / "US-Conform", species, derived=derived,
                         arm_b_files=(pick_file + ".csv", f"arm_b_t0_d{d_ha:g}.csv", "arm_continent.csv"))
    c = cells.covariates
    pp, ph, cp, ch = (c[f"{pick_file}:visits"], c[f"arm_b_t0_d{d_ha:g}:visits"], c["arm_continent:pick"],
                      c["arm_continent:ha"])
    r = np.corrcoef(np.log(pp + 1e-9), np.log(cp + 1e-9))[0, 1]
    emit(f"\n  eBird: {len(cells.counts)} cells in {len(states)} states; continental vs per-state pick "
         f"corr(log) {r:.4f}")
    arms = {"EcoScape": logged(c["ecoscape"])[:, None], "per-state pick": logged(pp)[:, None],
            "per-state pick + ha": np.column_stack([logged(pp), logged(ph)]),
            "continental pick": logged(cp)[:, None], "continental ha": logged(ch)[:, None],
            "continental pick + ha": np.column_stack([logged(cp), logged(ch)])}
    put("eBird", "spatial", gains(cells.counts, cells.effort, arms, block_folds(cells)))
    put("eBird", "states", gains(cells.counts, cells.effort, arms, np.array(cells.state)))

    # BBS: start points of all US and Canadian routes inside the grid.
    starts = load_starts(bbs)
    route_runs = runs(bbs, YEARS, countries=("840", "124"))
    counts = stop_counts(bbs, AOU[species], {i for v in route_runs.values() for i in v})
    keys = [k for k in starts if k in route_runs]
    xs, ys = transform("EPSG:4326", grid.crs, [starts[k][2] for k in keys], [starts[k][3] for k in keys])
    disc = {}
    for k, x, y in zip(keys, xs, ys):
        disc[k] = {f"{n}_{s}": disc_mean(a, grid.transform, x, y, km * 1000.0 / RES)
                   for n, a in (("pick", pick), ("ha", ha), ("hab", habitat))
                   for s, km in (("start", START_KM), ("route", ROUTE_KM))}
    keep = [k for k in keys if np.isfinite(disc[k]["hab_route"]) and disc[k]["hab_route"] > 0]
    country = np.array([starts[k][0] for k in keep])
    tot = {k: np.sum([counts.get(i, np.zeros(50)) for i in route_runs[k]], axis=0) for k in keep}
    effort = np.array([[np.log(len(route_runs[k]))] for k in keep])
    lat, lng = np.array([starts[k][3] for k in keep]), np.array([starts[k][2] for k in keep])
    us, ca = country == "840", country == "124"
    emit(f"\n  BBS {YEARS[0]}-{YEARS[1]}: {len(keep)} routes with habitat within {ROUTE_KM:g} km of the start "
         f"({int(us.sum())} US, {int(ca.sum())} Canada)")
    for s, stops in (("start", slice(0, 5)), ("route", slice(0, 50))):
        y = np.array([tot[k][stops].sum() for k in keep])
        dp, dh = (np.array([disc[k][f"{n}_{s}"] for k in keep]) for n in ("pick", "ha"))
        a = {"continental pick": logged(dp)[:, None], "continental ha": logged(dh)[:, None],
             "continental pick + ha": np.column_stack([logged(dp), logged(dh)])}
        name = f"BBS {s}"
        emit(f"  {name}: detections on {int((y[us] > 0).sum())} US and {int((y[ca] > 0).sum())} Canadian routes")
        put(name, "spatial", gains(y, effort, a, blocks(lat, lng)))
        if ca.sum() >= 30 and (y[ca] > 0).sum() >= 10:
            base = score(effort, y, None, us, ca)[0]
            res = {n: (score(effort, y, x, us, ca)[0] - base, -1, 1) for n, x in a.items()}
            put(f"{name}, US -> Canada", "transfer", res)
            sub = np.flatnonzero(ca)
            put(f"{name}, Canada", "spatial",
                gains(y[sub], effort[sub], {n: x[sub] for n, x in a.items()}, blocks(lat[sub], lng[sub])))

    # BBS US routes along paths, with per-state and EcoScape arms.
    routes = [r for r in load_routes(bbs, tiger) if r.rteno in route_runs and r.state[3:] in states]
    rows_b = []
    for st in states:
        mine = [r for r in routes if r.state == f"US-{st}"]
        if not mine:
            continue
        base_s, habitat_s, aff_s, crs_s = state_surfaces(sp_dir / f"US-{st}", species)
        for r in mine:
            ok = ~np.isnan(r.stops[:, 0])
            per = {}
            xs_s, ys_s = transform("EPSG:4326", crs_s, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, src in (("EcoScape", "EcoScape"), ("pp", "network eBird pick"), ("ph", "habitat amount")):
                arr, aff = base_s[src]
                v = np.full(50, np.nan)
                v[ok] = window_mean(arr, aff, xs_s, ys_s)
                per[name] = v
            xs_g, ys_g = transform("EPSG:4326", grid.crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            for name, arr in (("cp", pick), ("ch", ha)):
                v = np.full(50, np.nan)
                v[ok] = window_mean(arr, grid.transform, xs_g, ys_g)
                per[name] = v
            hv = np.full(50, np.nan)
            hv[ok] = window_mean(habitat_s.astype(float), aff_s, xs_s, ys_s)
            rows_b.append((r, f"US-{st}", len(route_runs[r.rteno]),
                           np.sum([counts.get(i, np.zeros(50)) for i in route_runs[r.rteno]], axis=0), per, hv))
    kp = []
    for r, st, n, t, per, hv in rows_b:
        valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
        if valid.sum() >= 40 and np.nanmax(hv[valid]) > 0:
            kp.append((r, st, n, t, per, valid))
    yb = np.array([k[3][k[5]].sum() for k in kp])
    eb = np.array([[np.log(k[2]), np.log(k[5].sum())] for k in kp])

    def cov(name):
        return logged(np.array([np.nanmean(k[4][name][k[5]]) for k in kp]))

    a = {"EcoScape": cov("EcoScape")[:, None], "per-state pick": cov("pp")[:, None],
         "per-state pick + ha": np.column_stack([cov("pp"), cov("ph")]), "continental pick": cov("cp")[:, None],
         "continental ha": cov("ch")[:, None], "continental pick + ha": np.column_stack([cov("cp"), cov("ch")])}
    emit(f"\n  BBS path: {len(kp)} US routes along 1999 paths")
    put("BBS path", "spatial", gains(yb, eb, a, blocks(np.array([k[0].lat for k in kp]),
                                                        np.array([k[0].lng for k in kp]))))
    if len({k[1] for k in kp}) >= 3:
        put("BBS path", "states", gains(yb, eb, a, np.array([k[1] for k in kp])))
    emit(f"  {species} done, {time.time() - t0:.0f} s\n")


def main() -> None:
    data, derived, bbs = (Path(a).expanduser() for a in sys.argv[1:4])
    species_list = sys.argv[4].split(",") if len(sys.argv) > 4 else list(SPECIES)
    tiger = data / "terrain_inputs" / "tl_2023_us_state" / "tl_2023_us_state.shp"
    table: dict = {}
    for sp in species_list:
        lines: list[str] = []

        def emit(s: str) -> None:
            print(s, flush=True)
            lines.append(s)

        run_species(sp, data, derived, bbs, tiger, emit, table)
        out_path(f"results_continent_{sp}.txt").write_text("\n".join(lines) + "\n")

    # Summary: one row per (species, dataset, scheme), one column per arm.
    out = ["# Continental experiment: held-out NB log-likelihood gain over effort only",
           "# (transfer rows: fit on US routes, score Canadian routes; '.' = arm not available)", ""]
    head = f"{'species':8s} {'dataset':28s} {'scheme':9s}" + "".join(f"{a:>22s}" for a in ARMS)
    out.append(head)
    rows = sorted({k[:3] for k in table}, key=lambda k: (species_list.index(k[0]), k[1], k[2]))
    for sp, ds, sc in rows:
        cells = []
        for a in ARMS:
            v = table.get((sp, ds, sc, a))
            cells.append(f"{'.':>22s}" if v is None else
                         f"{v[0]:+13.1f}" + (f" ({v[1]:>2d}/{v[2]:<2d})" if v[1] >= 0 else " " * 8))
        out.append(f"{sp:8s} {ds:28s} {sc:9s}" + "".join(cells))
    text = "\n".join(out) + "\n"
    print("\n" + text)
    out_path("results_continent.txt").write_text(text)


if __name__ == "__main__":
    main()
