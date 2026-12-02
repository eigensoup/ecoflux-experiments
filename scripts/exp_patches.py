"""E1: scores on isolated square habitat patches, for the draft's two approaches and for ecoflux.

An n x n habitat patch sits in the middle of a uniform matrix, with a margin of max(3d, 30) pixels.
For each patch size n, dispersal distance d and matrix level, we record at the patch centre, the
middle of an edge and a corner:

* steering model (the draft; habitat R = 1, matrix R = R_m):
  - Approach 1 (g = 4/d^2): visits N, self-visits N_self and distinct visitors S1, exactly, and the
    draft's approximation S1_draft (lattice probing with m sweeps, extrapolated late returns);
  - Approach 2 (g = 0.4/d^2, T = d^2 sweeps): S2 for weights k^-1/2, k^-1 and e^{-k/d^2};
* ecoflux model (habitat p = 1, matrix p = p_m, q = 1.5/d^2): visits psi, self-visits, distinct
  visitors S, and, with power-law step weights (k+1)^-beta e^{-k/d^2} as a mixture of killed walks
  (beta = 0.5, 1; J quadrature nodes), the all-visits score psi_beta and distinct visitors S_beta.

Usage: exp_patches.py [sizes] [ds] [m]   (env MATRIX_R, MATRIX_P, J)
"""

import os
import sys
import time

import numpy as np

from ecoqs import dispersal as dv
from ecoqs.out import out_path, progress

SIZES = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8,16,32,64").split(",")]
DS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "10,20,50").split(",")]
M_PROBE = int(sys.argv[3]) if len(sys.argv) > 3 else 20
MATRIX_R = [float(x) for x in os.environ.get("MATRIX_R", "10,100,10000").split(",")]
MATRIX_P = [float(x) for x in os.environ.get("MATRIX_P", "0.5,0.1,0.01").split(",")]
J = int(os.environ.get("J", "24"))
BETAS = (0.5, 1.0)

COLS = ["model", "d", "matrix", "n", "position", "visits", "nself", "distinct", "p_arrival_lo",
        "distinct_draft", "s2_k-0.5", "s2_k-1", "s2_exp", "visits_b0.5", "visits_b1", "distinct_b0.5",
        "distinct_b1", "seconds"]


def layout(n: int, d: float):
    margin = max(int(3 * d), 30)
    H = n + 2 * margin
    hab = np.zeros((H, H), bool)
    hab[margin:margin + n, margin:margin + n] = True
    c = margin + n // 2
    pos = {"centre": (c, c), "edge": (margin, c), "corner": (margin, margin)}
    if n == 1:
        pos = {"centre": (margin, margin)}
    return hab, pos


def steering(n, d, Rm, f):
    t0 = time.time()
    hab, pos = layout(n, d)
    R = np.where(hab, 1.0, Rm)
    net = dv.steering_network(R, 4.0 / d**2)
    h = net.vec(hab)
    tg = np.array([net.index[rc] for rc in pos.values()])
    ex, _ = dv.exact(net, h, tg)
    S = ex.distinct(h)
    u = dv.early_returns(net, M_PROBE)
    area = net.vec(dv.patch_areas(hab))
    nself_draft = dv.draft_nself(u[:, tg], d, area[tg])
    S_draft = ex.psi[tg] / nself_draft - h[tg]
    net2 = dv.steering_network(R, 0.4 / d**2)
    T = int(round(d**2))
    k = np.arange(1, T + 1, dtype=float)
    _, s2, _ = dv.sweeps(net2, h, T, {"k-0.5": k**-0.5, "k-1": k**-1.0, "exp": np.exp(-k / d**2)})
    for i, name in enumerate(pos):
        row = dict(model="steering", d=d, matrix=Rm, n=n, position=name, visits=ex.psi[tg[i]],
                   nself=ex.nself(net)[i], distinct=S[i], p_arrival_lo=1 - np.exp(-S[i]),
                   distinct_draft=S_draft[i], **{"s2_k-0.5": s2["k-0.5"][tg[i]],
                   "s2_k-1": s2["k-1"][tg[i]], "s2_exp": s2["exp"][tg[i]]}, seconds=time.time() - t0)
        f.write("\t".join(f"{row.get(c, np.nan):.6g}" if isinstance(row.get(c, np.nan), float)
                          else str(row.get(c)) for c in COLS) + "\n")


def ecoflux(n, d, pm, f):
    t0 = time.time()
    hab, pos = layout(n, d)
    p = np.where(hab, 1.0, pm)
    q = 1.5 / d**2
    net = dv.ecoflux_network(p, q)
    h = net.vec(hab)
    tg = np.array([net.index[rc] for rc in pos.values()])
    ex, _ = dv.exact(net, h, tg)
    S = ex.distinct(h)
    mix = {}
    for beta in BETAS:
        qs, ws = dv.gamma_mixture(beta, d**2, J)
        vis = np.zeros(len(tg))
        dis = np.zeros(len(tg))
        for qj, wj in zip(qs, ws):
            nj = dv.ecoflux_network(p, qj)
            ej, _ = dv.exact(nj, h, tg)
            vis += wj * ej.psi[tg]
            dis += wj * ej.distinct(h)
        mix[beta] = (vis, dis)
    for i, name in enumerate(pos):
        row = dict(model="ecoflux", d=d, matrix=pm, n=n, position=name, visits=ex.psi[tg[i]],
                   nself=ex.nself(net)[i], distinct=S[i], p_arrival_lo=1 - np.exp(-S[i]),
                   **{"visits_b0.5": mix[0.5][0][i], "visits_b1": mix[1.0][0][i],
                      "distinct_b0.5": mix[0.5][1][i], "distinct_b1": mix[1.0][1][i]},
                   seconds=time.time() - t0)
        f.write("\t".join(f"{row.get(c, np.nan):.6g}" if isinstance(row.get(c, np.nan), float)
                          else str(row.get(c)) for c in COLS) + "\n")


def main():
    jobs = [("steering", n, d, r) for d in DS for r in MATRIX_R for n in SIZES] + \
           [("ecoflux", n, d, pm) for d in DS for pm in MATRIX_P for n in SIZES]
    path = out_path("patches.tsv")
    with open(path, "w") as f:
        f.write(f"# E1 isolated patches; lattice probing m = {M_PROBE}; mixture J = {J}\n")
        f.write("\t".join(COLS) + "\n")
        for i, (model, n, d, lev) in enumerate(jobs):
            progress(i, len(jobs), f"{model} d={d:g} matrix={lev:g} n={n}")
            (steering if model == "steering" else ecoflux)(n, d, lev, f)
            f.flush()
            print(f"{model:8s} d {d:4g} matrix {lev:<6g} n {n:3d} done", flush=True)
    progress(len(jobs), len(jobs), "done")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
