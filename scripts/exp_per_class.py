"""Per-class decay lengths: does refitting the matrix resistance of each land-cover group help?

E9 showed that graded resistance between matrix classes carries signal (the uniform-gap arm
loses). Here the killing field of each land-cover *group* g is rescaled around the eBird pick,
``k_u -> k_u exp(beta_g)`` for matrix pixels u in g, which multiplies that group's decay length
by ``exp(-beta_g / 2)``. Groups follow the IUCN habitat codes of ``terrain.tif``: forest (1xx),
shrubland (3xx), grassland (4xx), artificial (14xx) and other (everything else passable).

Linearization. In visit coordinates ``M psi = h`` with ``M = diag(1/p) - (1 - q) A / 8`` and
``1/p = 1 - q + (1 - q) k``, so ``d M / d beta_g = diag(1_g (1/p - 1 + q))`` and

    J_g = d psi / d beta_g = -M^{-1} diag(1_g (1/p - 1 + q)) psi,

one extra solve per group. Averaged over a cell, ``log c(beta) ~ log c0 + sum_g beta_g z_g`` with
``z_g = J_g / c0`` (cell averages). The **per-class arm** adds the ``z_g`` to the pick's logged
covariate with a ridge penalty on their coefficients, the penalty chosen by inner 5-fold
spatial-block CV (an infinite penalty is the pick itself). Held-out scores use the usual outer
spatial blocks and leave-one-state-out folds.

External test. ``beta`` is then estimated on all eBird cells (penalty again by inner CV), the
network is re-solved exactly at that ``beta``, and the frozen surface is scored on BBS routes
next to the pick, habitat amount and EcoScape, as in ``exp_bbs.py``.

Usage: ``uv run python -u exp_per_class.py <US-Conform root> <derived dir> <bbs dir> <tiger shp> [species,...]``
"""

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.warp import transform
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from ecoqs.arm_b import cell_averages, load_state
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.validation import ECOSCAPE_DIR, block_folds, load_species, read_csv
from exp_ab_nested import logged, stem
from exp_bbs import AOU, FROZEN, YEARS, blocks, report, window_mean

GROUPS = {"forest": (1,), "shrubland": (3,), "grassland": (4,), "artificial": (14,), "other": None}
LAMBDAS = (0.3, 3.0, 30.0, 300.0, np.inf)
INNER = 5
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float32 if DEVICE == "mps" else torch.float64


def group_masks(state_dir: Path, habitat: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    with rasterio.open(state_dir / "terrain.tif") as src:
        major = src.read(1).astype(np.int64) // 100
    matrix = (habitat == 0) & (p > 0)
    named = np.zeros_like(matrix)
    out = {}
    for g, codes in GROUPS.items():
        if codes is not None:
            out[g] = matrix & np.isin(major, codes)
            named |= out[g]
    out["other"] = matrix & ~named
    return out


def solve_visits(p: np.ndarray, rhs: np.ndarray, q: float, op: StencilOperator | None = None):
    """``x`` with ``(diag(1/p) - (1 - q) A / 8) x = rhs``: ``x = p y``, ``(W - C) y = p rhs``."""
    op = op or StencilOperator(p, q, device=DEVICE, dtype=DTYPE)
    y, _ = conjugate_gradient(op, p * rhs, rtol=1e-5)
    return p * y, op


def rescale(p: np.ndarray, masks: dict[str, np.ndarray], beta: dict[str, float], q: float) -> np.ndarray:
    """Permeability whose killing is multiplied by ``exp(beta_g)`` on group ``g``."""
    out = p.copy()
    for g, m in masks.items():
        if beta.get(g, 0.0) != 0.0:
            out[m] = 1.0 / (1.0 - q + (1.0 / p[m] - 1.0 + q) * np.exp(beta[g]))
    return out


# --- ridge NB2 -------------------------------------------------------------------------

def _nll(params, x, y, pen):
    beta, a = params[:-1], params[-1]
    r = np.exp(-a)
    eta = x @ beta
    mu = np.exp(eta)
    lrm = np.logaddexp(np.log(r), eta)
    ll = np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1) + r * (np.log(r) - lrm) + y * (eta - lrm))
    g_eta = r * (y - mu) / (r + mu)
    g_r = np.sum(digamma(y + r) - digamma(r) + np.log(r) + 1.0 - lrm - (r + y) / (r + mu))
    grad = np.concatenate([x.T @ g_eta, [-r * g_r]])
    val = -ll + 0.5 * np.sum(pen * beta**2)
    return val, -grad + np.concatenate([pen * beta, [0.0]])


def fit_ridge(x, y, pen):
    start = np.zeros(x.shape[1] + 1)
    start[0] = np.log(y.mean() + 0.1)
    res = minimize(_nll, start, args=(x, y, pen), jac=True, method="L-BFGS-B",
                   options={"maxiter": 5000})
    return res.x


def loglik(params, x, y):
    return -_nll(params, x, y, np.zeros(x.shape[1]))[0]


def design(effort, base, z, train):
    x = np.column_stack([effort, base] + ([z] if z is not None else []))
    mean, sd = x[train].mean(0), x[train].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.hstack([np.ones((len(x), 1)), (x - mean) / sd]), mean, sd


def score_lam(effort, y, base, z, lam, train, test):
    if np.isinf(lam):
        x, *_ = design(effort, base, None, train)
        pen = np.zeros(x.shape[1])
    else:
        x, *_ = design(effort, base, z, train)
        pen = np.zeros(x.shape[1])
        pen[-z.shape[1]:] = lam
    params = fit_ridge(x[train], y[train], pen)
    return loglik(params, x[test], y[test])


def inner_lambda(effort, y, base, z, idx, lat, lng):
    keys = [f"{np.floor(a)}:{np.floor(b)}" for a, b in zip(lat[idx], lng[idx])]
    uniq = sorted(set(keys))
    order = np.random.default_rng(1).permutation(len(uniq))
    lab = np.array([{k: int(order[i] % INNER) for i, k in enumerate(uniq)}[k] for k in keys])
    e, yy, b, zz = effort[idx], y[idx], base[idx], z[idx]
    tot = [sum(score_lam(e, yy, b, zz, lam, lab != f, lab == f) for f in np.unique(lab)) for lam in LAMBDAS]
    return LAMBDAS[int(np.argmax(tot))]


def nested(effort, y, base, z, labels, lat, lng):
    pick, pc, base_e, lams = [], [], [], []
    for f in np.unique(labels):
        te, tr = labels == f, labels != f
        lam = inner_lambda(effort, y, base, z, np.flatnonzero(tr), lat, lng)
        lams.append(lam)
        pick.append(score_lam(effort, y, base, z, np.inf, tr, te))
        pc.append(score_lam(effort, y, base, z, lam, tr, te))
        x, *_ = design(effort, np.zeros((len(y), 0)), None, tr)
        base_e.append(loglik(fit_ridge(x[tr], y[tr], np.zeros(x.shape[1])), x[te], y[te]))
    return np.array(pick), np.array(pc), np.array(base_e), lams


def estimate_beta(effort, y, c0, jc, lat, lng):
    """``beta`` from all cells: one linearized ridge fit, penalty by inner CV."""
    base = logged(c0)[:, None]
    z = jc / (c0 + 1e-3 * c0[c0 > 0].mean())[:, None]
    lam = inner_lambda(effort, y, base, z, np.arange(len(y)), lat, lng)
    if np.isinf(lam):
        return {g: 0.0 for g in GROUPS}, lam
    allc = np.ones(len(y), bool)
    x, mean, sd = design(effort, base, z, allc)
    pen = np.zeros(x.shape[1])
    pen[-z.shape[1]:] = lam
    params = fit_ridge(x, y, pen)
    ne = effort.shape[1]
    a = params[1 + ne] / sd[ne]
    b = params[2 + ne : 2 + ne + z.shape[1]] / sd[ne + 1 :]
    return {g: float(np.clip(bb / a, -3.0, 3.0)) for g, bb in zip(GROUPS, b)}, lam


# --- passes over the states ------------------------------------------------------------

def state_pass(state_dir, species, beta, jac, routes, route_runs, derived, tag):
    """Solve the pick (rescaled by ``beta``); with ``jac`` also its group sensitivities and
    the BBS reference surfaces. Writes eBird cell averages; returns per-route stop arrays."""
    (t_net, d_net), d_ha = FROZEN[species]
    q = 1.5 / d_net**2
    p0, habitat, affine, crs = load_state(state_dir, t_net)
    masks = group_masks(state_dir, habitat, p0)
    p = rescale(p0, masks, beta, q)
    psi, op = solve_visits(p, habitat, q)
    surf = {"visits": psi}
    if jac:
        for g, m in masks.items():
            surf[f"J_{g}"] = -solve_visits(p, m * (1.0 / np.where(p > 0, p, 1.0) - 1.0 + q) * psi, q, op)[0]
    obs = list(read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv").values())
    cells = cell_averages(obs, surf, habitat, affine, crs)
    with (derived / species / state_dir.name / f"arm_pc{tag}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Square", *surf])
        for sq, val in cells.items():
            w.writerow([sq, *(val[k] for k in surf)])
    ref = {}
    if jac:
        ref["habitat amount"] = (solve_visits(np.ones_like(p0), habitat, 1.5 / d_ha**2)[0], affine)
        with rasterio.open(state_dir / "Output" / ECOSCAPE_DIR / "repopulation.tif") as src:
            ref["EcoScape"] = (src.read(1).astype(float), src.transform)
    allsurf = {k: (v, affine) for k, v in surf.items()} | ref
    out = {}
    for r in routes:
        if r.state != state_dir.name or r.rteno not in route_runs:
            continue
        ok = ~np.isnan(r.stops[:, 0])
        xs, ys = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
        per = {}
        for n, (a, aff) in allsurf.items():
            v = np.full(50, np.nan)
            v[ok] = window_mean(a, aff, xs, ys)
            per[n] = v
        hab = np.full(50, np.nan)
        hab[ok] = window_mean(habitat.astype(float), affine, xs, ys)
        out[r.rteno] = (r, per, hab)
    return out


def main() -> None:
    root, derived, bbs, tiger = (Path(a).expanduser() for a in sys.argv[1:5])
    species_list = sys.argv[5].split(",") if len(sys.argv) > 5 else list(AOU)
    routes = load_routes(bbs, tiger)
    route_runs = runs(bbs, YEARS)
    all_ids = {r for v in route_runs.values() for r in v}
    gnames = list(GROUPS)
    for species in species_list:
        (t_net, d_net), d_ha = FROZEN[species]
        print(f"{species}: pick theta {t_net:g}, d {d_net:g}", flush=True)
        states = sorted((root / species).glob("US-*"))
        r0 = {}
        for sd in states:
            r0 |= state_pass(sd, species, {}, True, routes, route_runs, derived, "0")
        cells = load_species(root, species, derived=derived, arm_b_files=("arm_pc0.csv",))
        cv = cells.covariates
        c0 = cv["arm_pc0:visits"]
        jc = np.column_stack([cv[f"arm_pc0:J_{g}"] for g in gnames])
        base = logged(c0)[:, None]
        z = jc / (c0 + 1e-3 * c0[c0 > 0].mean())[:, None]
        print(f"  eBird cells {len(c0)}; mean |z| by group: "
              + ", ".join(f"{g} {np.mean(np.abs(z[:, i])):.3f}" for i, g in enumerate(gnames)), flush=True)
        for scheme, labels in {"spatial blocks": block_folds(cells), "states": np.array(cells.state)}.items():
            pk, pc, be, lams = nested(cells.effort, cells.counts, base, z, labels, cells.lat, cells.lng)
            print(f"  [eBird {scheme}, {len(pk)} folds; gain over effort only]  pick {pk.sum() - be.sum():+.1f}   "
                  f"per-class {pc.sum() - be.sum():+.1f}   folds per-class > pick {int((pc > pk + 1e-9).sum())}"
                  f"/{len(pk)} (< {int((pc < pk - 1e-9).sum())})   penalties {[f'{l:g}' for l in lams]}", flush=True)
        beta, lam = estimate_beta(cells.effort, cells.counts, c0, jc, cells.lat, cells.lng)
        print(f"  full-eBird penalty {lam:g}; beta: " + ", ".join(f"{g} {b:+.2f}" for g, b in beta.items()))
        print("  decay-length multiplier exp(-beta/2): " + ", ".join(f"{g} {np.exp(-b / 2):.2f}" for g, b in beta.items()),
              flush=True)
        if all(b == 0.0 for b in beta.values()):
            print("  no per-class change selected; BBS test skipped\n")
            continue
        r1 = {}
        for sd in states:
            r1 |= state_pass(sd, species, beta, False, routes, route_runs, derived, "fit")
        counts = stop_counts(bbs, AOU[species], all_ids)
        rows = []
        for key, (r, per, hab) in r0.items():
            arms = {"network eBird pick": per["visits"], "per-class refit": r1[key][1]["visits"],
                    "habitat amount": per["habitat amount"], "EcoScape": per["EcoScape"]}
            valid = np.all([~np.isnan(v) for v in arms.values()], axis=0)
            if valid.sum() < 40 or np.nanmax(hab[valid]) <= 0:
                continue
            ids = route_runs[key]
            tot = np.sum([counts.get(i, np.zeros(50)) for i in ids], axis=0)
            rows.append((r, len(ids), tot[valid].sum(), valid.sum(), {n: v[valid].mean() for n, v in arms.items()}))
        lat = np.array([x[0].lat for x in rows])
        lng = np.array([x[0].lng for x in rows])
        y = np.array([x[2] for x in rows])
        eff = np.array([[np.log(x[1]), np.log(x[3])] for x in rows])
        cov = {n: np.array([x[4][n] for x in rows]) for n in rows[0][4]}
        print(f"  BBS routes: {len(rows)}")
        report("BBS routes (beta frozen from eBird)", y, eff, cov,
               {"spatial blocks": blocks(lat, lng), "states": np.array([x[0].state for x in rows])})
        print(flush=True)


if __name__ == "__main__":
    main()
