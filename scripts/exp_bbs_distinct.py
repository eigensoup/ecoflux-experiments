"""BBS accuracy of distinct visitors and power-law visits on the 50-species layers.

Usage: ``uv run python -u exp_bbs_distinct.py <layers dir> <species.csv> <C run out dir> <species,...>``
(env PARTS = distinct,power; BETAS; J; GAP_TOL; COARSEN). Output: results_distinct_<species>.txt,
bbs_distinct_<species>.csv (per-route covariates) and summary_distinct.tsv (one row per species,
period and response).

Each species reuses the frozen network pick of the C run (``exp_bbs_layers.py``, 600 m):
transmission table, theta and d, selected on P0 by the visit score psi. On the same grid, habitat and
permeability we compute:

* ``distinct``: the distinct-visitor score S (expected number of other habitat sources whose walker
  reaches the pixel), with q = 1.5/d^2 as for psi. S = psi/N_self - h, where N_self = M_vv G_vv does
  not depend on the sources; it comes from ``ecoflux solve --distinct --habitat-only`` (tiled
  certified bounds, relative gap ``GAP_TOL``) run with the route-disc pixels as sources, so only the
  pixels the scores average over are computed. psi is the C run's GPU visit solve, checked against
  its disc means; certified bounds on S are carried through.
* ``power b<beta>``: visits with step weights (k+1)^-beta e^{-k/T}, T = d^2/1.5 (the mean walk
  length of the exponential kernel), as a mixture of J killed-walk solves
  (``ecoqs.dispersal.gamma_mixture``). Distinct visitors with power-law weights would need J tiled
  solves per species and are not computed here.

S and the power-law scores are not selected on P0: they take psi's pick, which favours psi. Held-out
gains over effort only on P1 (2012-2018) and P2 (2019-2025), as in the C run, for habitat fraction,
network (psi), distinct, network + distinct, fraction + distinct and the power-law arms; and on P0,
for reference only.
"""

import csv
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from rasterio.warp import transform

from ecoqs import dispersal as dv
from ecoqs.metrics import metrics
from ecoqs.out import out_path, progress
from ecoqs.solvers import StencilOperator, conjugate_gradient
from exp_ab_nested import logged
from exp_bbs import blocks, visits
from exp_bbs_layers import lut
from exp_continent import gains
from exp_continental import disc_mean

PARTS = os.environ.get("PARTS", "distinct,power").split(",")
BETAS = tuple(float(b) for b in os.environ.get("BETAS", "0.5,1").split(","))
J = int(os.environ.get("J", "16"))
GAP_TOL = os.environ.get("GAP_TOL", "1e-2")
COARSEN = int(os.environ.get("COARSEN", "2"))
SUFFIX = "" if COARSEN == 1 else f"_{300 * COARSEN}m"
START_KM, ROUTE_KM = 3.5, 20.0
STOPS = ("start", "route")
PERIODS = {"P0": (2000, 2011), "P1": (2012, 2018), "P2": (2019, 2025)}
FROZEN = re.compile(r"frozen: network net (\w+) t([\d.]+) d([\d.]+),")


def frozen(c_out: Path, sp: str):
    for line in (c_out / f"results_layers_{sp}{SUFFIX}.txt").read_text().splitlines():
        m = FROZEN.search(line)
        if m:
            t, th, d = m.groups()
            return t, float(th), float(d)
    raise LookupError(f"no frozen pick for {sp} in {c_out}")


def layers(d_dir: Path):
    """Land cover, habitat and habitat fraction at the C run's resolution (as in exp_bbs_layers)."""
    with rasterio.open(d_dir / "landcover.tif") as src:
        lc, aff, crs = src.read(1), src.transform, src.crs
    with rasterio.open(d_dir / "habitat.tif") as src:
        hab = src.read(1) > 0
    if COARSEN > 1:
        f = COARSEN
        H, W = lc.shape[0] // f * f, lc.shape[1] // f * f
        frac = hab[:H, :W].astype(np.float32).reshape(H // f, f, W // f, f).mean(axis=(1, 3))
        lc, hab, aff = lc[:H:f, :W:f].copy(), frac >= 0.5, aff * Affine.scale(f)
    return lc, hab, aff, crs


def solve_distinct(p, src, aff, crs, ell, emit):
    """``ecoflux solve --distinct --habitat-only`` with sources ``src``: N_self on the pixels of ``src``."""
    with tempfile.TemporaryDirectory(prefix="bbs-distinct-") as tmp:
        prof = dict(driver="GTiff", height=p.shape[0], width=p.shape[1], count=1, dtype="float32", crs=crs,
                    transform=aff, compress="deflate", tiled=True)
        for name, a in (("p", p), ("h", src)):
            with rasterio.open(Path(tmp) / f"{name}.tif", "w", **prof) as dst:
                dst.write(a.astype(np.float32), 1)
        t0 = time.time()
        r = subprocess.run(["ecoflux", "solve", "--habitat", f"{tmp}/h.tif", "--permeability", f"{tmp}/p.tif",
                            "-d", f"{ell:g}", "--rtol", "1e-5", "--distinct", "--habitat-only", "--gap-tol", GAP_TOL,
                            "-o", f"{tmp}/v.tif"], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"ecoflux solve failed ({r.returncode}): {r.stderr[-2000:]}")
        for line in (r.stdout + r.stderr).strip().splitlines()[-6:]:
            emit(f"    | {line}")
        out = {}
        for key, name in (("psi", "v.tif"), ("lower", "v.distinct-lower.tif"), ("upper", "v.distinct-upper.tif"),
                          ("nself", "v.self-visits.tif")):
            with rasterio.open(Path(tmp) / name) as src:
                out[key] = src.read(1)
        return out, time.time() - t0


def power_visits(p, hab, ell, betas):
    """For each beta, sum_j omega_j psi(q_j): visits with step weights (k+1)^-beta e^{-k/T}, T = ell^2/1.5.
    The nodes q_j do not depend on beta, so the J solves are shared."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "mps" else torch.float64
    mix = {b: dv.gamma_mixture(b, ell**2 / 1.5, J) for b in betas}
    qs = mix[betas[0]][0]
    assert all(np.array_equal(m[0], qs) for m in mix.values())
    acc = {b: np.zeros(p.shape, np.float64) for b in betas}
    iters = []
    for j, q in enumerate(qs):
        op = StencilOperator(p, float(q), device=device, dtype=dtype)
        phi, it = conjugate_gradient(op, hab, rtol=1e-5)
        v = p * phi
        for b in betas:
            acc[b] += mix[b][1][j] * v
        iters.append(it)
        del op, phi, v
    return {b: a.astype(np.float32) for b, a in acc.items()}, iters


def run_species(row, d_dir, c_out, emit, summary):
    t0 = time.time()
    sp = row["key"]
    t, th, d = frozen(c_out, sp)
    net = f"net {t} t{th:g} d{d:g}"
    ell = d / COARSEN
    lc, hab, aff, crs = layers(d_dir)
    p = lut(d_dir / f"transmission_{t}.csv")[lc] ** th
    p[hab] = 1.0
    del lc
    emit(f"# {sp}: {row['common']} ({row['group']}); grid {p.shape[0]}x{p.shape[1]} ({aff.a:g} m), "
         f"habitat {int(hab.sum())} px; frozen pick {net} (ell {ell:g} px at {aff.a:g} m)")

    # Routes and existing covariates from the C run.
    with (d_dir / f"bbs_cov{SUFFIX}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    keys = [r["route"] for r in rows]
    R = {r["route"]: r for r in rows}
    xs, ys = transform("EPSG:4326", crs, [float(R[k]["lng"]) for k in keys], [float(R[k]["lat"]) for k in keys])
    pos = dict(zip(keys, zip(xs, ys)))
    rad = {"start": START_KM * 1000.0 / aff.a, "route": ROUTE_KM * 1000.0 / aff.a}

    def discs(a):
        return {k: {s: disc_mean(a, aff, *pos[k], rad[s]) for s in STOPS} for k in keys}

    def discs_one(a, k):
        return disc_mean(a, aff, *pos[k], rad["route"])

    cov = {c: {k: {s: float(R[k][f"{col}|{s}"]) for s in STOPS} for k in keys}
           for c, col in (("habitat fraction", "habitat fraction"), ("network", net))}

    if "distinct" in PARTS:
        # S = phi/G_vv - h = psi/N_self - h, and N_self = p G_vv does not depend on the sources. So N_self
        # is computed (tiled, certified) only on the pixels of the route discs, by giving the CLI those
        # pixels as sources with --habitat-only, and psi comes from the visit solve on the real habitat
        # (the same GPU solve as the C run). Bounds: with the disc sources s, G_vv lies in
        # [phi_s/(upper_s + s), phi_s/(lower_s + s)], so S lies in psi (lower_s + s)/psi_s - h, ...
        src = np.zeros(p.shape, bool)
        r = int(np.ceil(rad["route"]))
        for k in keys:
            col, row_ = ~aff * pos[k]
            i, j = int(row_), int(col)
            i0, i1, j0, j1 = max(i - r, 0), min(i + r + 1, p.shape[0]), max(j - r, 0), min(j + r + 1, p.shape[1])
            if i0 >= i1 or j0 >= j1:
                continue
            ii, jj = np.mgrid[i0:i1, j0:j1]
            src[i0:i1, j0:j1] |= (ii + 0.5 - row_) ** 2 + (jj + 0.5 - col) ** 2 <= rad["route"] ** 2
        src &= p > 0
        out, secs = solve_distinct(p, src, aff, crs, ell, emit)
        t1 = time.time()
        psi = visits(p, hab, ell)
        h = hab.astype(np.float32)
        ok = src & (out["nself"] > 0) & (out["psi"] > 0)
        S, lo, hi = (np.zeros(p.shape, np.float32) for _ in range(3))
        S[ok] = psi[ok] / out["nself"][ok] - h[ok]
        lo[ok] = psi[ok] * (out["lower"][ok] + 1) / out["psi"][ok] - h[ok]
        hi[ok] = psi[ok] * (out["upper"][ok] + 1) / out["psi"][ok] - h[ok]
        cov["distinct"] = discs(S)
        cov["distinct lower"] = discs(lo)
        cov["distinct upper"] = discs(hi)
        a = np.array([discs_one(psi, k) for k in keys])
        b = np.array([cov["network"][k]["route"] for k in keys])
        on = ok & hab
        big = on & (S > 1e-3 * S[on].max())
        emit(f"  distinct: N_self on {int(src.sum())} disc px ({src.mean():.0%} of the grid), {secs:.0f} s; visit "
             f"solve {time.time() - t1:.0f} s; psi vs C run: max rel diff {np.nanmax(np.abs(a / b - 1)):.2e}; on disc "
             f"habitat psi median {np.median(psi[on]):.3g}, S median {np.median(S[on]):.3g} (max {S[on].max():.3g}), "
             f"max rel gap of S {np.max((hi - lo)[big] / S[big]):.2e}")
        del out, psi, S, lo, hi, src
    if "power" in PARTS:
        t1 = time.time()
        vs, iters = power_visits(p, hab, ell, BETAS)
        for beta, v in vs.items():
            cov[f"power b{beta:g}"] = discs(v)
        emit(f"  power beta {', '.join(f'{b:g}' for b in BETAS)}: {J} shared solves, {sum(iters)} CG iterations "
             f"(max {max(iters)}), {time.time() - t1:.0f} s")
        del vs
    del p, hab

    with out_path(f"bbs_distinct_{sp}.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        names = list(cov)
        wr.writerow(["route"] + [f"{c}|{s}" for c in names for s in STOPS])
        for k in keys:
            wr.writerow([k] + [cov[c][k][s] for c in names for s in STOPS])

    arms = {"habitat fraction": ("habitat fraction",), "network": ("network",)}
    if "distinct" in cov:
        arms |= {"distinct": ("distinct",), "network + distinct": ("network", "distinct"),
                 "fraction + distinct": ("habitat fraction", "distinct")}
    arms |= {c: (c,) for c in cov if c.startswith("power")}

    def fmt(v):
        return f"D2 {v['D2']:.3f}  rho {v['rho']:.3f}  AUC {v['AUC']:.3f}"

    for per, yrs in PERIODS.items():
        ks = [k for k in keys if R[k][f"y_{per}_route"] != ""]
        lab = blocks(np.array([float(R[k]["lat"]) for k in ks]), np.array([float(R[k]["lng"]) for k in ks]))
        eff = np.array([[np.log(float(R[k][f"runs_{per}"]))] for k in ks])
        for s in STOPS:
            y = np.array([float(R[k][f"y_{per}_{s}"]) for k in ks])
            cols = {n: np.column_stack([logged(np.array([cov[c][k][s] for k in ks])) for c in cs])
                    for n, cs in arms.items()}
            try:
                res = gains(y, eff, cols, lab)
                m = {n: metrics(eff, y, x, lab, np.exp(eff[:, 0])) for n, x in cols.items()}
            except Exception as e:
                emit(f"  {per} {s}: FAILED {type(e).__name__}: {e}")
                continue
            tag = " (reference only: psi's pick was selected here)" if per == "P0" else ""
            emit(f"\n  {per} {yrs}, {s} response: {len(ks)} routes, detections on {int((y > 0).sum())}{tag}")
            for a in sorted(res, key=lambda a: -res[a][0]):
                emit(f"    {a:20s} {res[a][0]:+8.1f}   beats effort {res[a][1]}/{res[a][2]}   {fmt(m[a])}")
            for a in res:
                summary.writerow([sp, row["group"], net, per, s, a, f"{res[a][0]:.2f}", res[a][1], res[a][2],
                                  f"{m[a]['D2']:.4f}", f"{m[a]['AUC']:.4f}"])
    emit(f"\n{sp} done, {time.time() - t0:.0f} s")


def main() -> None:
    layers_dir, table, c_out = (Path(a).expanduser() for a in sys.argv[1:4])
    rows = {r["key"]: r for r in csv.DictReader(table.open())}
    species = sys.argv[4].split(",") if len(sys.argv) > 4 else list(rows)
    spath = out_path("summary_distinct.tsv")
    new = not spath.exists()
    with spath.open("a", newline="") as fh:
        summary = csv.writer(fh, delimiter="\t")
        if new:
            summary.writerow(["species", "group", "pick", "period", "response", "arm", "gain", "folds_beat",
                              "folds", "D2", "AUC"])
        for i, sp in enumerate(species):
            progress(i, len(species), sp)
            out = out_path(f"results_distinct_{sp}.txt")
            if out.exists() and f"\n{sp} done" in out.read_text():  # resumable
                print(f"{sp}: already done, skipped", flush=True)
                continue
            lines: list[str] = []

            def emit(s: str) -> None:
                print(s, flush=True)
                lines.append(s)
                out.write_text("\n".join(lines) + "\n")

            try:
                run_species(rows[sp], layers_dir / sp, c_out, emit, summary)
            except Exception as e:  # keep going with the next species
                emit(f"{sp}: FAILED {type(e).__name__}: {e}")
            fh.flush()


if __name__ == "__main__":
    main()
    progress(1, 1, "done")
