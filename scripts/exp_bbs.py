"""External validation on the Breeding Bird Survey, with configurations frozen from eBird.

Every arm's configuration (theta, d) was chosen on eBird before this script was written
(``results_ab_continuous.txt`` and ``results_habitat_amount.txt``: the most common smoothed
inner-CV pick under spatial blocks). Nothing is tuned on BBS, so BBS scores are an
out-of-sample test of both the covariates and the selection.

Arms (all log-transformed as in E3):

* ``EcoScape``: the published repopulation raster (half-Cauchy runs, the E3 reference);
* ``network default``: theta = 1 at the published dispersal distance d0, visits;
* ``network eBird pick``: the eBird-selected theta and d, visits;
* ``habitat amount``: theta = 0 (p = 1 everywhere) at the eBird-selected d;
* ``barrier only``: p in {0, 1} (passable or not) at the network pick's d, a new arm that
  tests whether the network's extra signal is just impassability;
* ``network pick + habitat amount``: both covariates.

BBS data: acceptable runs (RunType 1, primary observer) in 2012-2018, the eBird window.
Response per route: total count over runs, with log(number of runs) as the effort covariate.
Covariates: mean over the route's stops of the 3 x 3-pixel mean around each stop (the
support of an eBird cell), then logged. A second analysis uses five 10-stop segments per route
with folds by route.

Also writes eBird cell averages of the barrier-only arm (``arm_bar_d<d>.csv``) and scores the
frozen arms on eBird for comparison (optimistic there, since the picks came from eBird).

Usage: ``uv run python -u exp_bbs.py <US-Conform root> <derived dir> <bbs dir> <tiger state shp>``
"""

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.warp import transform

from ecoqs.arm_b import cell_averages, load_state
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import DISPERSAL, logged
from exp_ab_select import score

AOU = {"acowoo": 4070, "pilwoo": 4050, "stejay": 4780}
# Frozen from eBird: (theta, d) of the network pick, and d of the habitat-amount pick.
FROZEN = {"acowoo": ((0.0625, 180.0), 11.25),
          "pilwoo": ((1.0, 2.625), 2.625),
          "stejay": ((0.25, 5.5), 5.5)}
YEARS = (2012, 2018)


def visits(p: np.ndarray, habitat: np.ndarray, d: float) -> np.ndarray:
    """Expected visits ``w phi`` of the killed network with permeability ``p``."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "mps" else torch.float64
    op = StencilOperator(p, 1.5 / d**2, device=device, dtype=dtype)
    phi, _ = conjugate_gradient(op, habitat, rtol=1e-5)
    return p * phi


def state_surfaces(state_dir: Path, species: str) -> tuple[dict[str, tuple[np.ndarray, object]], np.ndarray, object, object]:
    """Per-pixel arm surfaces with their affine transforms; habitat; transform; CRS."""
    (t_net, d_net), d_ha = FROZEN[species]
    d0 = DISPERSAL[species]
    p1, habitat, affine, crs = load_state(state_dir, 1.0)
    passable = (p1 > 0).astype(float)
    p_pick, *_ = load_state(state_dir, t_net)
    out = {"network default": visits(p1, habitat, d0),
           "network eBird pick": visits(p_pick, habitat, d_net),
           "habitat amount": visits(np.ones_like(p1), habitat, d_ha),
           "barrier only": visits(passable, habitat, d_net)}
    surfaces = {k: (v, affine) for k, v in out.items()}
    with rasterio.open(state_dir / "Output" / ECOSCAPE_DIR / "repopulation.tif") as src:
        surfaces["EcoScape"] = (src.read(1).astype(float), src.transform)
    return surfaces, habitat, affine, crs


def window_mean(a: np.ndarray, affine, xs, ys) -> np.ndarray:
    """3 x 3-pixel mean around each projected point; NaN outside the raster."""
    inv = ~affine
    out = np.full(len(xs), np.nan)
    for k, (x, y) in enumerate(zip(xs, ys)):
        col, row = inv * (x, y)
        i, j = int(np.floor(row)), int(np.floor(col))
        if 1 <= i < a.shape[0] - 1 and 1 <= j < a.shape[1] - 1:
            out[k] = a[i - 1 : i + 2, j - 1 : j + 2].mean()
    return out


def write_barrier_table(state_dir: Path, out: Path, surface: np.ndarray, habitat, affine, crs, d: float) -> None:
    rows = list(read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv").values())
    cells = cell_averages(rows, {"visits": surface}, habitat, affine, crs)
    target = out / f"arm_bar_d{d:g}.csv"
    with target.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Square", "visits", "visits_in_hab"])
        for sq, v in cells.items():
            w.writerow([sq, v["visits"], v["visits_in_hab"]])


def report(title, y, effort, cov, labels_by_scheme, arms_extra=()):
    ref_name = "EcoScape"
    print(f"  {title}")
    arms = {name: logged(v)[:, None] for name, v in cov.items()}
    arms["network pick + habitat amount"] = np.column_stack(
        [logged(cov["network eBird pick"]), logged(cov["habitat amount"])])
    for scheme, labels in labels_by_scheme.items():
        folds = np.unique(labels)
        base = np.array([score(effort, y, None, labels != f, labels == f)[0] for f in folds])
        res = {n: np.array([score(effort, y, x, labels != f, labels == f)[0] for f in folds])
               for n, x in arms.items()}
        ref = res[ref_name]
        print(f"    [{scheme}, {len(folds)} folds; held-out log-lik gain over effort only]")
        for n in sorted(res, key=lambda k: -res[k].sum()):
            print(f"      {n:32s} {res[n].sum() - base.sum():+8.1f}   folds beating effort {int((res[n] > base).sum())}/{len(folds)}"
                  f"   beating EcoScape {int((res[n] > ref).sum())}/{len(folds)}")


def blocks(lat: np.ndarray, lng: np.ndarray, folds: int = 10) -> np.ndarray:
    keys = [f"{np.floor(a)}:{np.floor(b)}" for a, b in zip(lat, lng)]
    uniq = sorted(set(keys))
    order = np.random.default_rng(0).permutation(len(uniq))
    lab = {k: int(order[i] % folds) for i, k in enumerate(uniq)}
    return np.array([lab[k] for k in keys])


def main() -> None:
    root, derived, bbs, tiger = (Path(a).expanduser() for a in sys.argv[1:5])
    species_list = sys.argv[5].split(",") if len(sys.argv) > 5 else list(AOU)
    routes = load_routes(bbs, tiger)
    route_runs = runs(bbs, YEARS)
    all_run_ids = {r for v in route_runs.values() for r in v}
    print(f"# BBS {YEARS[0]}-{YEARS[1]}: {len(routes)} US routes with a matched 1999 path; "
          f"{sum(1 for r in routes if r.rteno in route_runs)} with acceptable runs")
    for species in species_list:
        counts = stop_counts(bbs, AOU[species], all_run_ids)
        states = {d.name: d for d in sorted((root / species).glob("US-*"))}
        rows = []  # (route, state, n_runs, stop totals (50,), {arm: per-stop (50,)}, has_hab)
        for st, state_dir in states.items():
            mine = [r for r in routes if r.state == st and r.rteno in route_runs]
            surfaces, habitat, affine, crs = state_surfaces(state_dir, species)
            write_barrier_table(state_dir, derived / species / st, surfaces["barrier only"][0],
                                habitat, affine, crs, FROZEN[species][0][1])
            if not mine:
                continue
            for r in mine:
                ok = ~np.isnan(r.stops[:, 0])
                xs, ys = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
                per = {}
                for name, (a, aff) in surfaces.items():
                    v = np.full(50, np.nan)
                    v[ok] = window_mean(a, aff, xs, ys)
                    per[name] = v
                hab = np.full(50, np.nan)
                hab[ok] = window_mean(habitat.astype(float), affine, xs, ys)
                ids = route_runs[r.rteno]
                tot = np.sum([counts.get(i, np.zeros(50)) for i in ids], axis=0)
                rows.append((r, st, len(ids), tot, per, hab))
            print(f"  {species}/{st}: {len(mine)} routes", flush=True)
        # Keep routes with every arm defined on at least 40 stops and some habitat on the route.
        keep = []
        for row in rows:
            r, st, n, tot, per, hab = row
            valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
            if valid.sum() >= 40 and np.nanmax(hab[valid]) > 0:
                keep.append((r, st, n, tot, per, valid))
        print(f"{species}: {len(keep)} routes kept, {int(sum(k[3].sum() for k in keep))} birds counted, "
              f"detected on {sum(1 for k in keep if k[3].sum() > 0)} routes", flush=True)
        if len(keep) < 30:
            print("  too few routes; skipped")
            continue
        lat = np.array([k[0].lat for k in keep])
        lng = np.array([k[0].lng for k in keep])
        st_lab = np.array([k[1] for k in keep])
        y = np.array([k[3][k[5]].sum() for k in keep])
        effort = np.array([[np.log(k[2]), np.log(k[5].sum())] for k in keep])
        names = list(keep[0][4])
        cov = {n: np.array([np.nanmean(k[4][n][k[5]]) for k in keep]) for n in names}
        schemes = {"spatial blocks": blocks(lat, lng)}
        if len(set(st_lab)) >= 3:
            schemes["states"] = st_lab
        report("routes", y, effort, cov, schemes)
        # 10-stop segments, folds by the route's block.
        seg_y, seg_e, seg_cov, seg_block = [], [], {n: [] for n in names}, []
        rb = schemes["spatial blocks"]
        for idx, k in enumerate(keep):
            for s in range(5):
                sl = np.zeros(50, bool)
                sl[10 * s : 10 * s + 10] = True
                sel = sl & k[5]
                if sel.sum() < 8:
                    continue
                seg_y.append(k[3][sel].sum())
                seg_e.append([np.log(k[2]), np.log(sel.sum())])
                for n in names:
                    seg_cov[n].append(np.mean(k[4][n][sel]))
                seg_block.append(rb[idx])
        report("10-stop segments", np.array(seg_y), np.array(seg_e),
               {n: np.array(v) for n, v in seg_cov.items()},
               {"spatial blocks (by route)": np.array(seg_block)})
        # The same frozen arms on eBird (optimistic: picks were made on these data).
        (t_net, d_net), d_ha = FROZEN[species]
        stem_pick = f"arm_b_d{d_net:g}" if t_net == 1.0 else f"arm_b_t{t_net:g}_d{d_net:g}"
        d0 = DISPERSAL[species]
        files = (f"arm_b_d{d0:g}.csv", stem_pick + ".csv", f"arm_b_t0_d{d_ha:g}.csv", f"arm_bar_d{d_net:g}.csv")
        cells = load_species(root, species, derived=derived, arm_b_files=tuple(dict.fromkeys(files)))
        c = cells.covariates
        ecov = {"EcoScape": c["ecoscape"], "network default": c[f"arm_b_d{d0:g}:visits"],
                "network eBird pick": c[f"{stem_pick}:visits"], "habitat amount": c[f"arm_b_t0_d{d_ha:g}:visits"],
                "barrier only": c[f"arm_bar_d{d_net:g}:visits"]}
        report("eBird cells (same frozen arms; optimistic for the picks)", cells.counts, cells.effort, ecov,
               {"spatial blocks": block_folds(cells), "states": np.array(cells.state)})
        print(flush=True)


if __name__ == "__main__":
    main()
