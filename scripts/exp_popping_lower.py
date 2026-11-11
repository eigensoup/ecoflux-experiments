"""Ingredients of the lower bound for Problem ``prob:depth``(a) on the open box.

1. Finite-box tail. By monotonicity (Theorem ``thm:popping-monotone``), setting p = 0 on a grid
   of lines splits the L-box into M independent boxes of side l and can only lower the depth, so
   P(D_L < t) <= P(D_l < t)^M (Proposition ``prop:popping-decorrelation``). The lower half of the
   conjecture follows if P(D_{Kd} >= s d) >= a exp(-b s). Here: the empirical tail of D_{4d}.
2. The return bound. g_B(0,0) for the walk killed at rate q = 1.5/d^2 and on leaving the box
   of radius d, by an exact sparse solve; Theorem ``thm:depth-bounds``(ii) then gives
   E D >= (1 - 1/e) floor((g - 1) ln M) with M = (L / (2d + 1))^2.

Usage: ``uv run python -u exp_popping_lower.py``
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from exp_popping_scaling import run


def green_center(d: int) -> float:
    rho = d
    side = 2 * rho + 1
    n = side * side
    q = 1.5 / d**2
    idx = np.arange(n).reshape(side, side)
    rows, cols, vals = [], [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            a = idx[max(dr, 0) : side + min(dr, 0), max(dc, 0) : side + min(dc, 0)]
            b = idx[max(-dr, 0) : side + min(-dr, 0), max(-dc, 0) : side + min(-dc, 0)]
            rows.append(a.ravel()); cols.append(b.ravel())
    r = np.concatenate(rows); c = np.concatenate(cols)
    Q = sp.csr_matrix(((1 - q) / 8 * np.ones(len(r)), (r, c)), shape=(n, n))
    e = np.zeros(n); e[idx[rho, rho]] = 1.0
    x = spla.spsolve((sp.identity(n) - Q).tocsc(), e)
    return float(x[idx[rho, rho]])


def main() -> None:
    rng = np.random.default_rng(11)
    print("[1] tail of the depth of a box of side 4d (open box, p = 1)")
    print("d\ttrials\tP(D>=0.5d)\tP(D>=d)\tP(D>=1.5d)\tP(D>=2d)\tP(D>=2.5d)\tE D / d")
    for d, trials in ((4, 4000), (8, 2000), (16, 1000), (32, 300)):
        D = np.array([run(4 * d, 1.5 / d**2, rng)[0] for _ in range(trials)], float) / d
        print(f"{d}\t{trials}\t" + "\t".join(f"{np.mean(D >= s):.2e}" for s in (0.5, 1, 1.5, 2, 2.5))
              + f"\t{D.mean():.2f}", flush=True)
    print("[2] g_B(0,0), B the box of radius d, killing 1.5/d^2; (g - 1) / ln d")
    for d in (4, 8, 16, 32, 64, 128):
        g = green_center(d)
        print(f"    d = {d}: g = {g:.3f}, (g - 1)/ln d = {(g - 1) / np.log(d):.3f}", flush=True)


if __name__ == "__main__":
    main()
