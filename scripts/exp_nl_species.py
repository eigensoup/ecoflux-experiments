"""Nonlinear settlement models as abundance covariates: select on eBird, test on BBS.

Usage: ``uv run python -u exp_nl_species.py <US-Conform root> <derived dir> <bbs dir>
<tiger state shp> <species>``. Output: results_nl_<species>.txt.

Model (``ecoqs.nonlinear``): ``N`` juveniles are born on every habitat pixel and disperse by the
killed walk with the species' frozen eBird pick ``(theta, d)`` (``exp_bbs.FROZEN``). Each step a
walker on habitat settles with probability ``s (1 - S / K)``, where ``S`` is the density already
settled; optionally it also survives the step only with probability ``exp(-n / C)`` given the
local density ``n``. The covariate is the settled density, averaged over each eBird cell or BBS
stop as in ``exp_bbs``.

Grid, in the mean-field (``N -> inf``) limit: ``s`` in (0.05, 0.2, 0.5) with ``K`` in
(inf, 2, 1, 0.5, 0.25), and ``s`` in (0.05, 0.2, 0.5) with crowding ``C`` in (1, 0.25).
``K = C = inf`` is linear: settlement at a constant rate.

Protocol:
1. Score every configuration on eBird cells by held-out spatial blocks (10 folds), log scale.
2. Freeze two picks: the best linear settlement (``K = C = inf``) and the best nonlinear one.
   Picks use eBird only, so eBird scores for them are optimistic; BBS is untouched.
3. Rerun the nonlinear pick with integer walkers (residual splitting, ``N`` in (1, 4), the mean
   of 4 runs) to see whether finite populations change the scores.
4. Score on BBS routes, with the arms of ``exp_bbs``: EcoScape, the linear killed network's
   visits at the eBird pick, habitat amount, and the pick plus habitat amount.
"""

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rasterio.warp import transform

from ecoqs.out import out_path
from ecoqs.arm_b import cell_averages, load_state
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.nonlinear import Model, mean_field, simulate
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged
from exp_ab_select import score
from exp_bbs import AOU, FROZEN, YEARS, blocks, state_surfaces, window_mean

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "mps" else torch.float64
TAIL = 1e-4

# NL_S="0.005,0.01,0.02,0.05" overrides the settlement rates; output then gets suffix "_s<first>-<last>".
S_VALUES = tuple(float(v) for v in os.environ.get("NL_S", "0.05,0.2,0.5").split(","))
SUFFIX = "" if S_VALUES == (0.05, 0.2, 0.5) else f"_s{S_VALUES[0]:g}-{S_VALUES[-1]:g}"
GRID = ([(f"s{s:g}_K{K:g}", s, K, np.inf) for s in S_VALUES
         for K in (np.inf, 2.0, 1.0, 0.5, 0.25)]
        + [(f"s{s:g}_C{C:g}", s, np.inf, C) for s in S_VALUES for C in (1.0, 0.25)])
WALKERS = (1, 4)
REPS = 4


def linear(tag: str) -> bool:
    return tag.endswith("_Kinf")


def write_table(path: Path, rows: list[dict], surface: np.ndarray, habitat, affine, crs) -> None:
    cells = cell_averages(rows, {"settled": surface}, habitat, affine, crs)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Square", "settled", "settled_in_hab"])
        for sq, v in cells.items():
            w.writerow([sq, v["settled"], v["settled_in_hab"]])


def route_means(a: np.ndarray, affine, crs, mine) -> list[np.ndarray]:
    out = []
    for r in mine:
        ok = ~np.isnan(r.stops[:, 0])
        xs, ys = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
        v = np.full(50, np.nan)
        v[ok] = window_mean(a, affine, xs, ys)
        out.append(v)
    return out


def heldout(effort, y, x, labels) -> np.ndarray:
    return np.array([score(effort, y, x, labels != f, labels == f)[0] for f in np.unique(labels)])


def report(emit, title: str, y, effort, arms: dict[str, np.ndarray], schemes: dict[str, np.ndarray],
           ref: str = "EcoScape") -> None:
    emit(f"  {title}")
    for scheme, labels in schemes.items():
        base = heldout(effort, y, None, labels)
        res = {n: heldout(effort, y, x, labels) for n, x in arms.items()}
        emit(f"    [{scheme}, {len(base)} folds; held-out log-lik gain over effort only]")
        for n in sorted(res, key=lambda k: -res[k].sum()):
            emit(f"      {n:40s} {res[n].sum() - base.sum():+8.1f}   folds beating effort "
                 f"{int((res[n] > base).sum())}/{len(base)}   beating {ref} {int((res[n] > res[ref]).sum())}/{len(base)}")


def main() -> None:
    root, derived, bbs, tiger = (Path(a).expanduser() for a in sys.argv[1:5])
    species = sys.argv[5]
    result_file = out_path(f"results_nl_{species}{SUFFIX}.txt")
    lines: list[str] = []

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    (theta, d), _ = FROZEN[species]
    q = 1.5 / d**2
    emit(f"# {species}: killed walk at the eBird pick theta {theta:g}, d {d:g} (q {q:.4f}); "
         f"{len(GRID)} mean-field configurations; device {DEVICE}")
    routes = load_routes(bbs, tiger)
    route_runs = runs(bbs, YEARS)
    counts = stop_counts(bbs, AOU[species], {r for v in route_runs.values() for r in v})
    states = {sd.name: sd for sd in sorted((root / species).glob("US-*"))}

    # Pass 1: mean-field grid and baseline surfaces; eBird tables and BBS route covariates.
    route_rows = []  # (route, state, n_runs, totals, {arm: per-stop}, habitat per-stop)
    for st, sd in states.items():
        p, h, affine, crs = load_state(sd, theta)
        rows = list(read_csv(sd / "Output" / ECOSCAPE_DIR / "observations.csv").values())
        mine = [r for r in routes if r.state == st and r.rteno in route_runs]
        per: dict[str, list[np.ndarray]] = {}
        base, *_ = state_surfaces(sd, species)
        for name in ("EcoScape", "network eBird pick", "habitat amount"):
            a, aff = base[name]
            per[name] = route_means(a, aff, crs, mine)
        for tag, s, K, C in GRID:
            out = mean_field(Model(p=p, h=h, q=q, s=s, K=K, C=C), device=DEVICE, dtype=DTYPE,
                             tail=TAIL).settled[0]
            write_table(derived / species / st / f"arm_nl_{tag}.csv", rows, out, h, affine, crs)
            per[f"nl {tag}"] = route_means(out, affine, crs, mine)
        hab = route_means(h.astype(float), affine, crs, mine)
        for k, r in enumerate(mine):
            ids = route_runs[r.rteno]
            tot = np.sum([counts.get(i, np.zeros(50)) for i in ids], axis=0)
            route_rows.append((r, st, len(ids), tot, {n: v[k] for n, v in per.items()}, hab[k]))
        emit(f"  {st}: {p.shape[0]}x{p.shape[1]} px, {len(mine)} BBS routes, {time.time() - t0:.0f} s")

    # Selection on eBird spatial blocks.
    files = tuple(f"arm_nl_{tag}.csv" for tag, *_ in GRID)
    cells = load_species(root, species, derived=derived, arm_b_files=files)
    labels = block_folds(cells)
    base_e = heldout(cells.effort, cells.counts, None, labels)
    scores = {}
    for tag, *_ in GRID:
        x = logged(cells.covariates[f"arm_nl_{tag}:settled"])[:, None]
        scores[tag] = heldout(cells.effort, cells.counts, x, labels).sum() - base_e.sum()
    emit(f"\neBird spatial-block scores ({len(cells.counts)} cells; gain over effort only):")
    for tag in sorted(scores, key=lambda k: -scores[k]):
        emit(f"  {tag:14s} {scores[tag]:+8.1f}{'   (linear)' if linear(tag) else ''}")
    pick_lin = max((t for t in scores if linear(t)), key=scores.get)
    pick_nl = max((t for t in scores if not linear(t)), key=scores.get)
    emit(f"picks: linear settlement {pick_lin}, nonlinear {pick_nl}")

    # Pass 2: integer walkers at the nonlinear pick.
    _, s, K, C = next(g for g in GRID if g[0] == pick_nl)
    route_iter = iter(range(len(route_rows)))
    walker_tags = [f"walkers N={N}" for N in WALKERS]
    idx = 0
    for st, sd in states.items():
        p, h, affine, crs = load_state(sd, theta)
        rows = list(read_csv(sd / "Output" / ECOSCAPE_DIR / "observations.csv").values())
        mine = [r for r in routes if r.state == st and r.rteno in route_runs]
        model = Model(p=p, h=h, q=q, s=s, K=K, C=C)
        for N, wt in zip(WALKERS, walker_tags):
            acc = None
            for rep in range(REPS):
                o = simulate(model, N, 1, "residual", seed=100 * N + rep, device=DEVICE,
                             dtype=DTYPE, tail=TAIL).settled[0]
                acc = o if acc is None else acc + o
            surf = acc / REPS
            write_table(derived / species / st / f"arm_nlw_N{N}_{pick_nl}.csv", rows, surf, h,
                        affine, crs)
            for k, v in enumerate(route_means(surf, affine, crs, mine)):
                route_rows[idx + k][4][wt] = v
        idx += len(mine)
        emit(f"  walkers {st}: {time.time() - t0:.0f} s")
    del route_iter

    # BBS routes, as in exp_bbs.
    keep = []
    for r, st, n, tot, per, hab in route_rows:
        valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
        if valid.sum() >= 40 and np.nanmax(hab[valid]) > 0:
            keep.append((r, st, n, tot, per, valid))
    emit(f"\nBBS: {len(keep)} routes kept, {int(sum(k[3].sum() for k in keep))} birds")
    y = np.array([k[3][k[5]].sum() for k in keep])
    effort = np.array([[np.log(k[2]), np.log(k[5].sum())] for k in keep])

    def cov(name):
        return np.array([np.nanmean(k[4][name][k[5]]) for k in keep])

    arm_names = {"EcoScape": "EcoScape", "network eBird pick": "network eBird pick",
                 "habitat amount": "habitat amount",
                 f"linear settlement {pick_lin}": f"nl {pick_lin}",
                 f"nonlinear {pick_nl} (mean field)": f"nl {pick_nl}"}
    arm_names.update({f"nonlinear {pick_nl} ({wt})": wt for wt in walker_tags})
    arms = {label: logged(cov(src))[:, None] for label, src in arm_names.items()}
    ha = logged(cov("habitat amount"))
    arms["network pick + habitat amount"] = np.column_stack([logged(cov("network eBird pick")), ha])
    arms[f"nonlinear {pick_nl} + habitat amount"] = np.column_stack([logged(cov(f"nl {pick_nl}")), ha])
    arms[f"linear settlement {pick_lin} + habitat amount"] = np.column_stack([logged(cov(f"nl {pick_lin}")), ha])
    lat = np.array([k[0].lat for k in keep])
    lng = np.array([k[0].lng for k in keep])
    schemes = {"spatial blocks": blocks(lat, lng)}
    st_lab = np.array([k[1] for k in keep])
    if len(set(st_lab)) >= 3:
        schemes["states"] = st_lab
    report(emit, "BBS routes (configurations frozen from eBird)", y, effort, arms, schemes)

    # The same arms on eBird cells (optimistic for the picks).
    pick_file = f"arm_b_t{theta:g}_d{d:g}" if theta != 1.0 else f"arm_b_d{d:g}"
    _, d_ha = FROZEN[species]
    extra = (pick_file + ".csv", f"arm_b_t0_d{d_ha:g}.csv") + tuple(
        f"arm_nlw_N{N}_{pick_nl}.csv" for N in WALKERS)
    cells = load_species(root, species, derived=derived, arm_b_files=files + extra)
    c = cells.covariates
    e_arms = {"EcoScape": logged(c["ecoscape"])[:, None],
              "network eBird pick": logged(c[f"{pick_file}:visits"])[:, None],
              "habitat amount": logged(c[f"arm_b_t0_d{d_ha:g}:visits"])[:, None],
              f"linear settlement {pick_lin}": logged(c[f"arm_nl_{pick_lin}:settled"])[:, None],
              f"nonlinear {pick_nl} (mean field)": logged(c[f"arm_nl_{pick_nl}:settled"])[:, None]}
    for N, wt in zip(WALKERS, walker_tags):
        e_arms[f"nonlinear {pick_nl} ({wt})"] = logged(c[f"arm_nlw_N{N}_{pick_nl}:settled"])[:, None]
    report(emit, "eBird cells (optimistic: picks made here)", cells.counts, cells.effort, e_arms,
           {"spatial blocks": block_folds(cells), "states": np.array(cells.state)})
    emit(f"\nTotal time {time.time() - t0:.0f} s.")
    result_file.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
