"""The theta-d trade-off: two decay lengths, and whether matrix classes matter.

In visit coordinates ``M = diag(p^-theta) - (1 - q) A / 8 = (1 - q) [L8 + diag(k)]`` with
``L8 = I - A / 8`` and killing field ``k = (p^-theta - 1 + q) / (1 - q)``. The logged,
standardized covariate depends on (theta, d) only through ``k`` (note, Proposition
``prop:two-lengths``). Two summaries:

* ``l_hab = sqrt(0.375 / k_hab)``, ``k_hab = q / (1 - q)``: decay length inside habitat (~ d / 2);
* ``l_mat``: the pixel-weighted median over passable matrix pixels of ``sqrt(0.375 / k)``.

Part 1 asks how well inner-CV scores on eBird (all cells, visits) are explained by
(l_hab, l_mat) versus (theta, d), and by each length alone.

Part 2 tests whether matrix *classes* matter, with a **uniform-gap** arm: habitat p = 1,
impassable p = 0, every passable matrix pixel the same p chosen so its killing equals the
pick's median matrix killing, at the pick's q. If it matches the pick, only the habitat /
matrix / barrier split matters; if it loses, graded class resistance carries signal.
Frozen arms are scored on eBird and on BBS routes as in ``exp_bbs.py``.

Usage: ``uv run python -u exp_theta_d.py <US-Conform root> <derived dir> <bbs dir> <tiger shp> [species,...]``
"""

import csv
import sys
from pathlib import Path

import numpy as np
from rasterio.warp import transform

from ecoqs.arm_b import cell_averages, load_state
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_continuous import available_configs, inner_scores, quad_features
from exp_ab_nested import DISPERSAL, logged, stem
from exp_bbs import AOU, FROZEN, YEARS, blocks, report, visits, window_mean


def killing(p: np.ndarray, theta: float, q: float) -> np.ndarray:
    return (p ** -theta - 1.0 + q) / (1.0 - q)


def matrix_p(root: Path, species: str) -> np.ndarray:
    """Permeabilities (theta = 1) of every passable non-habitat pixel, subsampled."""
    rng = np.random.default_rng(0)
    vals = []
    for state_dir in sorted((root / species).glob("US-*")):
        p, h, _, _ = load_state(state_dir, 1.0)
        m = p[(h == 0) & (p > 0)]
        vals.append(rng.choice(m, min(len(m), 200_000), replace=False))
    return np.concatenate(vals)


def r2(x: np.ndarray, y: np.ndarray) -> float:
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return 1.0 - np.var(y - x @ beta) / np.var(y)


def part1(root, derived, species, pm) -> None:
    configs = available_configs(derived, species)
    cells = load_species(root, species, derived=derived,
                         arm_b_files=tuple(stem(t, d) + ".csv" for t, d in configs))
    cols = [logged(cells.covariates[f"{stem(t, d)}:visits"]) for t, d in configs]
    sc = inner_scores(cells.effort, cells.counts, cols, np.arange(len(cells.counts)), cells.lat, cells.lng)
    th = np.array([t for t, _ in configs])
    dd = np.array([d for _, d in configs])
    q = 1.5 / dd**2
    l_hab = np.sqrt(0.375 * (1 - q) / q)
    l_mat = np.array([np.median(np.sqrt(0.375 / killing(pm, t, qq))) for t, qq in zip(th, q)])
    a, b = np.log(th), np.log(dd)
    u, v = np.log(l_hab), np.log(l_mat)
    one = np.ones_like(a)
    print(f"  [part 1] {len(configs)} configurations (visits), inner-CV score range {np.ptp(sc):.1f}")
    print(f"    R^2 quadratic in (log theta, log d): {r2(quad_features(a, b), sc):.3f}   "
          f"in (log l_hab, log l_mat): {r2(quad_features(u, v), sc):.3f}")
    print(f"    R^2 quadratic in log l_mat alone: {r2(np.column_stack([one, v, v**2]), sc):.3f}   "
          f"in log l_hab alone: {r2(np.column_stack([one, u, u**2]), sc):.3f}")
    order = np.argsort(-sc)[:5]
    for k in order:
        print(f"    top: theta {th[k]:g}, d {dd[k]:g} -> l_hab {l_hab[k]:6.1f} px, l_mat {l_mat[k]:5.2f} px, "
              f"score {sc[k] - sc.max():+.1f}")


def gap_p(pm: np.ndarray, theta: float, q: float) -> float:
    """Uniform matrix permeability (theta = 1) with the pick's median matrix killing."""
    k_med = float(np.median(killing(pm, theta, q)))
    return 1.0 / (1.0 + k_med * (1.0 - q) - q)


def main() -> None:
    root, derived, bbs, tiger = (Path(a).expanduser() for a in sys.argv[1:5])
    species_list = sys.argv[5].split(",") if len(sys.argv) > 5 else list(AOU)
    routes = load_routes(bbs, tiger)
    route_runs = runs(bbs, YEARS)
    all_ids = {r for v in route_runs.values() for r in v}
    for species in species_list:
        print(f"{species}:", flush=True)
        pm = matrix_p(root, species)
        part1(root, derived, species, pm)
        (t_net, d_net), d_ha = FROZEN[species]
        q = 1.5 / d_net**2
        pg = gap_p(pm, t_net, q)
        print(f"  [part 2] pick theta {t_net:g}, d {d_net:g}: uniform matrix p = {pg:.3f} "
              f"(gap length {np.sqrt(0.375 / killing(np.array([pg]), 1.0, q))[0]:.2f} px)", flush=True)
        counts = stop_counts(bbs, AOU[species], all_ids)
        rows = []
        for state_dir in sorted((root / species).glob("US-*")):
            p1, habitat, affine, crs = load_state(state_dir, 1.0)
            p_pick, *_ = load_state(state_dir, t_net)
            p_gap = np.where(habitat > 0, 1.0, np.where(p1 > 0, pg, 0.0))
            surf = {"network eBird pick": visits(p_pick, habitat, d_net),
                    "uniform gap": visits(p_gap, habitat, d_net),
                    "habitat amount": visits(np.ones_like(p1), habitat, d_ha)}
            obs = list(read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv").values())
            cells = cell_averages(obs, {"visits": surf["uniform gap"]}, habitat, affine, crs)
            with (derived / species / state_dir.name / f"arm_gap_d{d_net:g}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["Square", "visits", "visits_in_hab"])
                for sq, val in cells.items():
                    w.writerow([sq, val["visits"], val["visits_in_hab"]])
            for r in routes:
                if r.state != state_dir.name or r.rteno not in route_runs:
                    continue
                ok = ~np.isnan(r.stops[:, 0])
                xs, ys = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
                per = {n: window_mean(a, affine, xs, ys) for n, a in surf.items()}
                hab = window_mean(habitat.astype(float), affine, xs, ys)
                valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
                if valid.sum() < 40 or np.nanmax(hab[valid]) <= 0:
                    continue
                ids = route_runs[r.rteno]
                tot = np.sum([counts.get(i, np.zeros(50)) for i in ids], axis=0)[ok]
                rows.append((r, state_dir.name, len(ids), tot[valid].sum(), valid.sum(),
                             {n: v[valid].mean() for n, v in per.items()}))
        lat = np.array([x[0].lat for x in rows])
        lng = np.array([x[0].lng for x in rows])
        y = np.array([x[3] for x in rows])
        eff = np.array([[np.log(x[2]), np.log(x[4])] for x in rows])
        cov = {n: np.array([x[5][n] for x in rows]) for n in rows[0][5]}
        # ``report`` measures against an arm named EcoScape and adds pick + habitat amount.
        cov["EcoScape"] = cov["habitat amount"]
        print(f"  BBS routes: {len(rows)} (reference column 'EcoScape' = habitat amount here)")
        report("BBS routes", y, eff, cov, {"spatial blocks": blocks(lat, lng), "states": np.array([x[1] for x in rows])})
        stem_pick = stem(t_net, d_net)
        cells = load_species(root, species, derived=derived,
                             arm_b_files=(stem_pick + ".csv", f"arm_gap_d{d_net:g}.csv", f"arm_b_t0_d{d_ha:g}.csv"))
        c = cells.covariates
        ecov = {"network eBird pick": c[f"{stem_pick}:visits"], "uniform gap": c[f"arm_gap_d{d_net:g}:visits"],
                "habitat amount": c[f"arm_b_t0_d{d_ha:g}:visits"]}
        ecov["EcoScape"] = ecov["habitat amount"]
        report("eBird cells (frozen; optimistic for the pick)", cells.counts, cells.effort, ecov,
               {"spatial blocks": block_folds(cells), "states": np.array(cells.state)})
        print(flush=True)


if __name__ == "__main__":
    main()
