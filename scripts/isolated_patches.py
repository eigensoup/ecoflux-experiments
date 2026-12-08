"""Visit scores of small habitat patches under the killed walk (notes: "Penalizing isolated populations").

A k x k habitat patch (h = p = 1) sits at the centre of an n x n raster whose other pixels have
permeability ``p_out`` and no habitat. For the centre pixel v we report the visit score psi_v and the
expected number of visits N(v,v) by a walker started at v, from a direct sparse solve of
psi = h + Q^T psi with Q(u, w) = alpha p_w, alpha = (1 - q)/8, q = 3/(2 l^2).

For contrast, "reflecting" redraws a blocked move among the passable neighbours, so a walker leaves an
enclosed patch only by stopping (rate q). Reference: open habitat gives psi = 1/q.

Usage: ``uv run python scripts/isolated_patches.py [l]``; prints a TSV table.
"""

import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

ELL = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
Q_STOP = 1.5 / ELL**2
N = 301
NBRS = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]


def centre_scores(p: np.ndarray, h: np.ndarray, reflecting: bool = False) -> tuple[float, float]:
    idx = np.flatnonzero(p.ravel() > 0)
    pos = {u: i for i, u in enumerate(idx)}
    rows, cols, vals = [], [], []
    for u in idx:
        i, j = divmod(int(u), N)
        nb = [(i + a, j + b) for a, b in NBRS if 0 <= i + a < N and 0 <= j + b < N and p[i + a, j + b] > 0]
        if reflecting and not nb:  # nowhere to go: the walker stays until it stops
            nb = [(i, j)]
        for ii, jj in nb:
            w = (1 - Q_STOP) / len(nb) if reflecting else (1 - Q_STOP) / 8 * p[ii, jj]
            rows.append(pos[int(u)])
            cols.append(pos[ii * N + jj])
            vals.append(w)
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(len(idx), len(idx)))
    lu = sla.splu((sp.identity(len(idx), format="csc") - Q.T).tocsc())
    k = pos[(N // 2) * N + N // 2]
    psi = lu.solve(h.ravel()[idx])[k]
    e = np.zeros(len(idx))
    e[k] = 1.0
    return psi, lu.solve(e)[k]  # N(v,v) = [(I - Q^T)^{-1}]_{vv}


def main() -> None:
    print(f"# l = {ELL:g}, q = {Q_STOP:.3g}, raster {N}x{N}; open habitat psi = 1/q = {1 / Q_STOP:.0f}")
    print("patch\tsurroundings\tpsi_centre\tN_vv\tpsi_centre_reflecting")
    c = N // 2
    for k in (1, 2, 3, 5, 10, 20):
        s = slice(c - k // 2, c - k // 2 + k)
        for name, p_out in (("barrier p=0", 0.0), ("matrix p=0.3", 0.3), ("open matrix p=1", 1.0)):
            p = np.full((N, N), p_out)
            h = np.zeros((N, N))
            p[s, s] = 1.0
            h[s, s] = 1.0
            psi, nvv = centre_scores(p, h)
            refl = f"{centre_scores(p, h, reflecting=True)[0]:.1f}" if p_out == 0.0 else "-"
            print(f"{k}x{k}\t{name}\t{psi:.2f}\t{nvv:.2f}\t{refl}", flush=True)
    psi, nvv = centre_scores(np.ones((N, N)), np.ones((N, N)))
    print(f"{N}x{N}\tall habitat\t{psi:.1f}\t{nvv:.2f}\t-")


if __name__ == "__main__":
    main()
