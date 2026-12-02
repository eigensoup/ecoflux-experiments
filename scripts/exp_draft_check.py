"""E3: checks of the draft's approximations and of the new ecoflux code, on small rasters.

Parts (argument 1, comma-separated; default all):

* ``extrap``: draft Approach 1. Self-visits from lattice probing (m sweeps) plus extrapolated late
  returns, against the exact N_self = M_vv G_vv, on open habitat, isolated patches and a random
  landscape; d in {20, 50}, m in {10, 20, 30, 50}. Relative errors of N_self and of S1.
* ``kernel``: draft Approach 2. The weighted visit profile of a single source in open habitat
  (g = 0.4/d^2, T = d^2) against the draft's kernel table, for weights k^-1/2, k^-1 and e^{-k/d^2}.
* ``quad``: power-law step weights as a mixture of killed walks. The mixture of J exact ecoflux
  solves against the direct weighted sum of sweeps, on a random landscape; J in {8, ..., 32}.
* ``cli``: ``ecoflux solve --distinct`` (Rust, tiled certified bounds) against the exact Python
  values on a random landscape: bounds must contain the exact score.
"""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy import special

from ecoqs import dispersal as dv
from ecoqs.network import synthetic_landscape
from ecoqs.out import out_path, progress

PARTS = (sys.argv[1] if len(sys.argv) > 1 else "extrap,kernel,quad,cli").split(",")
SMOKE = os.environ.get("SMOKE") == "1"  # tiny sizes, to test the script itself
D_EXTRAP, M_EXTRAP = ((8.0,), (4, 6)) if SMOKE else ((20.0, 50.0), (10, 20, 30, 50))
D_KERNEL, D_QUAD, D_CLI = ((8.0,), (6.0,), (5.0,)) if SMOKE else ((20.0, 50.0), (10.0, 20.0), (5.0, 10.0, 20.0))
rng = np.random.default_rng(20261201)


def landscapes(d):
    """(name, habitat mask, matrix-is-hostile resistance raster) for the steering model."""
    out = []
    H = int(6 * d) + 1
    out.append(("open", np.ones((H, H), bool)))
    for n in (4, 16, 64):
        m = max(int(3 * d), 30)
        hab = np.zeros((n + 2 * m, n + 2 * m), bool)
        hab[m:m + n, m:m + n] = True
        out.append((f"patch{n}", hab))
    _, h = synthetic_landscape(int(5 * d), int(5 * d), seed=7)
    out.append(("random", h > 0))
    return out


def part_extrap(f):
    f.write("# extrap: draft Approach 1 self-visits vs exact (steering, habitat R=1, matrix R=100)\n")
    f.write("landscape\td\tm\tsample\tn_pixels\tnself_relerr_median\tnself_relerr_p90\tnself_relerr_max\t"
            "s1_relerr_median\ts1_relerr_max\tseconds\n")
    for d in D_EXTRAP:
        for name, hab in landscapes(d):
            R = np.where(hab, 1.0, 100.0)
            net = dv.steering_network(R, 4.0 / d**2)
            h = net.vec(hab)
            H, W = hab.shape
            # Sample: all of a central window for open habitat (away from the border), else habitat
            # pixels plus matrix pixels within d of habitat.
            if name == "open":
                c = H // 2
                win = np.zeros_like(hab)
                win[c - 10:c + 11, c - 10:c + 11] = True
                cand = {"interior": win}
            else:
                from scipy import ndimage
                near = ndimage.distance_transform_edt(~hab) <= d
                cand = {"habitat": hab, "matrix_near": near & ~hab}
            area = net.vec(dv.patch_areas(hab))
            samples = {}
            for sample, mask in cand.items():
                pix = np.flatnonzero(net.vec(mask) > 0)
                if len(pix) > 400:
                    pix = rng.choice(pix, 400, replace=False)
                ex, _ = dv.exact(net, h, pix)
                samples[sample] = (pix, ex, ex.nself(net), ex.distinct(h))
            for m in M_EXTRAP:
                t0 = time.time()
                u = dv.early_returns(net, m)  # once per landscape and m, shared by the samples
                for sample, (pix, ex, ns, S) in samples.items():
                    nd = dv.draft_nself(u[:, pix], d, area[pix])
                    Sd = ex.psi[pix] / nd - h[pix]
                    e = np.abs(nd / ns - 1)
                    es = np.abs(Sd / np.where(S > 1e-12, S, np.nan) - 1)
                    f.write(f"{name}\t{d:g}\t{m}\t{sample}\t{len(pix)}\t{np.median(e):.3g}\t"
                            f"{np.percentile(e, 90):.3g}\t{e.max():.3g}\t{np.nanmedian(es):.3g}\t"
                            f"{np.nanmax(es):.3g}\t{time.time() - t0:.1f}\n")
                    f.flush()
                    print(f"extrap {name} d {d:g} m {m} {sample}: median {np.median(e):.2%}, max {e.max():.2%}",
                          flush=True)


def part_kernel(f):
    f.write("# kernel: draft Approach 2 profile of one source in open habitat vs the draft's table\n")
    f.write("d\tweights\trho\tdirection\ts2\ttable\tratio\n")
    for d in D_KERNEL:
        T = int(round(d**2))
        H = int(2 * 3 * d) + 1
        c = H // 2
        net = dv.steering_network(np.ones((H, H)), 0.4 / d**2)
        h = np.zeros(net.M.shape[0])
        h[net.index[c, c]] = 1.0
        k = np.arange(1, T + 1, dtype=float)
        W = {"k-0.5": k**-0.5, "k-1": k**-1.0, "exp": np.exp(-k / d**2)}
        _, s2, _ = dv.sweeps(net, h, T, W)
        for name, a in s2.items():
            r = net.raster(a)
            for rho in (1, 2, 4, 8, 16, 32, 64, 100):
                if rho > 2 * d:
                    continue
                for direction, (rr, cc) in (("axis", (c, c + rho)),
                                            ("diagonal", (c + int(rho / 2**0.5), c + int(rho / 2**0.5)))):
                    rh = float(np.hypot(rr - c, cc - c))
                    if rh == 0:
                        continue
                    if name == "k-0.5":
                        table = 1.0 / (np.pi**0.5 * rh)
                    elif name == "k-1":
                        table = np.exp(-rh**2 / T) / (np.pi * rh**2)
                    else:
                        table = 2.0 / np.pi * special.k0(2 * rh / d)
                    f.write(f"{d:g}\t{name}\t{rh:.3g}\t{direction}\t{r[rr, cc]:.6g}\t{table:.6g}\t"
                            f"{r[rr, cc] / table:.4g}\n")
        print(f"kernel d {d:g} done", flush=True)


def part_quad(f):
    f.write("# quad: mixture of J ecoflux solves vs direct weighted sweeps, w_k = (k+1)^-beta e^{-k/T}\n")
    f.write("d\tbeta\tJ\tvisits_relerr_median\tvisits_relerr_max\tdistinct_relerr_median\tseconds\n")
    for d in D_QUAD:
        T = d**2
        p, h = synthetic_landscape(int(6 * d), int(6 * d), seed=11)
        net0 = dv.ecoflux_network(p, 0.0)
        hv = net0.vec(h > 0)
        K = int(8 * T)
        for beta in (0.5, 1.0):
            ks = np.arange(0, K + 1, dtype=float)
            w = (ks + 1) ** -beta * np.exp(-ks / T)
            # Direct: sum_k w_k (Q0^T)^k h, with w_0 = 1 for the release.
            _, s, _ = dv.sweeps(net0, hv, K, {"w": w[1:]})
            direct = hv + s["w"]
            for J in (8, 12, 16, 24, 32):
                t0 = time.time()
                qs, ws = dv.gamma_mixture(beta, T, J)
                vis = np.zeros_like(hv)
                for qj, wj in zip(qs, ws):
                    ex, _ = dv.exact(dv.ecoflux_network(p, qj), hv, np.array([0]))
                    vis += wj * ex.psi
                e = np.abs(vis / np.where(direct > 1e-12, direct, np.nan) - 1)
                f.write(f"{d:g}\t{beta:g}\t{J}\t{np.nanmedian(e):.3g}\t{np.nanmax(e):.3g}\tnan\t"
                        f"{time.time() - t0:.1f}\n")
                f.flush()
                print(f"quad d {d:g} beta {beta} J {J}: max rel err {np.nanmax(e):.1e}", flush=True)


def part_cli(f):
    f.write("# cli: ecoflux solve --distinct (tiled certified bounds) vs exact\n")
    f.write("d\tgap_tol\tpixels\tcontained\tmax_relerr_distinct\tmax_abserr_distinct\tmax_rel_gap\tseconds\n")
    side = 64 if SMOKE else 256
    for d in D_CLI:
        p, h = synthetic_landscape(side, side, seed=3)
        q = 1.5 / d**2
        net = dv.ecoflux_network(p, q)
        hv = net.vec(h > 0)
        tg = np.flatnonzero(rng.uniform(size=net.M.shape[0]) < 0.05)
        ex, _ = dv.exact(net, hv, tg)
        S = ex.distinct(hv)
        with tempfile.TemporaryDirectory() as tmp:
            tr = from_origin(0, side * 300.0, 300.0, 300.0)
            for name, a in (("p", p), ("h", h)):
                with rasterio.open(Path(tmp) / f"{name}.tif", "w", driver="GTiff", height=side, width=side,
                                   count=1, dtype="float32", crs="EPSG:5070", transform=tr) as dst:
                    dst.write(a.astype("float32"), 1)
            for gap in (1e-2, 1e-3):
                t0 = time.time()
                out = Path(tmp) / "v.tif"
                subprocess.run(["ecoflux", "solve", "--habitat", f"{tmp}/h.tif", "--permeability",
                                f"{tmp}/p.tif", "-d", f"{d:g}", "--backend", "cpu", "--rtol", "1e-10",
                                "--distinct", "--gap-tol", f"{gap:g}", "-o", str(out)], check=True,
                               capture_output=True)
                rd = {s: rasterio.open(Path(tmp) / f"v.{s}.tif").read(1).astype(float)[net.keep][tg]
                      for s in ("distinct", "distinct-lower", "distinct-upper")}
                tol = 1e-5 * np.maximum(1.0, np.abs(S))  # float32 output and the CG tolerance
                inside = (rd["distinct-lower"] <= S + tol) & (S <= rd["distinct-upper"] + tol)
                big = S > 1e-3 * S.max()  # relative errors are meaningless where S ~ 0
                err = np.abs(rd["distinct"] - S)[big] / S[big]
                gapv = (rd["distinct-upper"] - rd["distinct-lower"])[big] / S[big]
                abserr = np.abs(rd["distinct"] - S).max()
                f.write(f"{d:g}\t{gap:g}\t{len(tg)}\t{inside.mean():.4f}\t{err.max():.3g}\t{abserr:.3g}\t{gapv.max():.3g}\t"
                        f"{time.time() - t0:.1f}\n")
                f.flush()
                print(f"cli d {d:g} gap {gap:g}: contained {inside.mean():.2%}, max rel err {err.max():.1e}",
                      flush=True)


def main():
    path = out_path("draft_check.txt")
    with open(path, "w") as f:
        for i, part in enumerate(PARTS):
            progress(i, len(PARTS), part)
            {"extrap": part_extrap, "kernel": part_kernel, "quad": part_quad, "cli": part_cli}[part](f)
            f.write("\n")
    progress(len(PARTS), len(PARTS), "done")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
