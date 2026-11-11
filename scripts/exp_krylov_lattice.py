"""Krylov lower bound on a two-dimensional lattice (Theorem thm:lattice-sweeps).

Landscape: n x L box, p = 1, habitat = the column x = 0, q = 1.5/d^2. For each m, computes the best
2-norm approximation of the solution in the Krylov space K_m (Lanczos basis, full reorthogonalization)
and compares its decay with the closed-form rate t = arccosh(1 + delta/(2a)) and with the bound
c_1 q (r^m - r^{2n-m}) / sqrt(L).

Usage: ``uv run python exp_krylov_lattice.py``
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def stencil(n: int, L: int, q: float) -> sp.csr_matrix:
    """Normalized EcoScape operator S for p = 1 on an n x L box (king moves, index y*n + x)."""
    T = lambda k: sp.identity(k) + sp.diags([np.ones(k - 1)] * 2, [-1, 1])
    return ((1 - q) / 8 * (sp.kron(T(L), T(n)) - sp.identity(n * L))).tocsr()


def best_krylov_errors(S, s, x, m_max):
    """Relative 2-norm error of the best approximation of x in K_m(S, s), for m = 1..m_max."""
    V, errs, nx = [s / np.linalg.norm(s)], [], np.linalg.norm(x)
    for _ in range(m_max):
        Q = np.array(V).T
        errs.append(np.linalg.norm(x - Q @ (Q.T @ x)) / nx)
        w = S @ V[-1]
        w -= Q @ (Q.T @ w)
        w -= Q @ (Q.T @ w)
        V.append(w / np.linalg.norm(w))
    return np.array(errs)


def main() -> None:
    print("# d, closed-form rate t*d, fitted decay rate*d, bound holds, smallest m for eps = 1e-4 / 1e-6,"
          " (d/2) ln(1/eps)")
    for d in (4, 8, 16, 32):
        q, n, L = 1.5 / d**2, 10 * d, 6 * d
        S = stencil(n, L, q)
        s = np.zeros(n * L)
        s[np.arange(L) * n] = 1.0
        x = sla.spsolve((sp.identity(n * L) - S).tocsc(), s)
        lam = 1 + 2 * np.cos(np.pi / (L + 1))
        a, b = (1 - q) * lam / 8, (1 - q) * (lam - 1) / 8
        t = np.arccosh(1 + (1 - b - 2 * a) / (2 * a))
        r = np.exp(-t)
        c1 = np.sqrt(2 / (L + 1)) / np.tan(np.pi / (2 * (L + 1)))
        errs = best_krylov_errors(S, s, x, 8 * d)
        ms = np.arange(1, len(errs) + 1)
        bound = c1 * q * (r**ms - r**(2 * n - ms)) / np.sqrt(L)
        slope = -np.polyfit(ms[d:3 * d], np.log(errs[d:3 * d]), 1)[0]
        hit = [int(np.argmax(errs <= e)) + 1 if (errs <= e).any() else None for e in (1e-4, 1e-6)]
        print(f"d={d:3d}  t*d={t * d:.3f}  fitted*d={slope * d:.3f}  bound holds={bool(np.all(errs >= bound))}"
              f"  m(1e-4)={hit[0]}  m(1e-6)={hit[1]}  (d/2)ln: {d / 2 * np.log(1e4):.1f} / {d / 2 * np.log(1e6):.1f}",
              flush=True)


if __name__ == "__main__":
    main()
