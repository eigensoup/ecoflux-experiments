"""Exact restoration gains for the killed network in visit coordinates.

In visit coordinates ``psi = W phi`` the network equation is ``M psi = s`` with
``M = diag(mu) - (1 - q) / 8 * A``, ``mu_u = 1 / p_u`` (note, Section ``sec:related``). Restoring
a set ``S`` of pixels to full permeability sets ``mu_u = 1`` on ``S``; it changes only diagonal
entries. With ``G = M^{-1}`` and ``J = a^T psi`` for a nonnegative weight ``a`` (``a = s``: total
habitat visits), the exact gain is the ``|S| x |S|`` Woodbury formula

    J(S) - J = (G a)_S^T (D_S^{-1} - G_SS)^{-1} psi_S,    D_S = diag(mu_u - 1),

(Proposition ``prop:restoration``). For ``a = s`` both outer vectors equal ``psi``. The set
function ``S -> J(S)`` is supermodular, so greedy restoration by single-pixel gains carries no
approximation guarantee.

Everything here is dense and meant for test maps of a few thousand pixels.
"""

from itertools import combinations

import numpy as np

from .network import DIRS, neighbour_values


def visit_operator(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the dense ``M`` on active pixels (``p > 0``) and the active-pixel index map."""
    active = p > 0
    index = -np.ones(p.shape, dtype=np.int64)
    index[active] = np.arange(active.sum())
    n = int(active.sum())
    m = np.diag(1.0 / p[active])
    for dr, dc in DIRS:
        iv = neighbour_values(index.astype(float) + 1.0, dr, dc).astype(np.int64) - 1
        edge = active & (iv >= 0)
        m[index[edge], iv[edge]] -= (1.0 - q) / 8.0
    return m, index


def set_gain(g: np.ndarray, psi: np.ndarray, adj: np.ndarray, mu: np.ndarray,
             s_idx: list[int]) -> float:
    """Exact gain of restoring the pixels ``s_idx`` (``mu -> 1``) from the current ``G``.

    ``adj = G a`` is the adjoint solution; for ``a = s`` it equals ``psi``.
    """
    if not s_idx:
        return 0.0
    idx = np.asarray(s_idx)
    alpha = mu[idx] - 1.0
    if np.any(alpha <= 0):
        raise ValueError("pixel already at full permeability")
    k = np.diag(1.0 / alpha) - g[np.ix_(idx, idx)]
    return float(adj[idx] @ np.linalg.solve(k, psi[idx]))


def restore(g: np.ndarray, mu: np.ndarray, u: int) -> np.ndarray:
    """Return ``G`` after restoring pixel ``u`` (Sherman--Morrison)."""
    alpha = mu[u] - 1.0
    col = g[:, u]
    return g + alpha / (1.0 - alpha * g[u, u]) * np.outer(col, col)


def greedy(g: np.ndarray, s: np.ndarray, mu: np.ndarray, candidates: list[int],
           budget: int) -> tuple[list[int], float]:
    """Greedy restoration by exact single-pixel marginal gains of ``J = s^T psi``."""
    g, mu = g.copy(), mu.copy()
    chosen: list[int] = []
    total = 0.0
    pool = list(candidates)
    for _ in range(budget):
        psi = g @ s
        alpha = mu[pool] - 1.0
        diag = g[pool, pool]
        gains = alpha * psi[pool] ** 2 / (1.0 - alpha * diag)
        k = int(np.argmax(gains))
        u = pool.pop(k)
        total += float(gains[k])
        g = restore(g, mu, u)
        mu[u] = 1.0
        chosen.append(u)
    return chosen, total


def best_subset(g: np.ndarray, s: np.ndarray, mu: np.ndarray, candidates: list[int],
                budget: int) -> tuple[tuple[int, ...], float]:
    """Exhaustive optimum over subsets of size ``budget`` (small candidate sets only)."""
    psi = g @ s
    best, arg = -np.inf, ()
    for sub in combinations(candidates, budget):
        val = set_gain(g, psi, psi, mu, list(sub))
        if val > best:
            best, arg = val, sub
    return arg, best


# --- cluster decomposition with a guarantee (note, Theorem ``thm:restoration-clusters``) ---

def capacitance(g: np.ndarray, mu: np.ndarray, cand: list[int]) -> np.ndarray:
    """``A = diag(alpha)^{-1} - G_CC`` on the candidate set; a symmetric nonsingular M-matrix."""
    idx = np.asarray(cand)
    return np.diag(1.0 / (mu[idx] - 1.0)) - g[np.ix_(idx, idx)]


def cluster_eta(g: np.ndarray, mu: np.ndarray, cand: list[int], labels: np.ndarray) -> float:
    """``eta = rho(A_0^{-1} E)`` for the block splitting of ``A`` by cluster ``labels``."""
    a = capacitance(g, mu, cand)
    same = labels[:, None] == labels[None, :]
    a0 = np.where(same, a, 0.0)
    e = np.where(same, 0.0, -a)
    return float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(a0, e)))))


def linkage(coords: np.ndarray, radius: float) -> np.ndarray:
    """Single-linkage clusters: candidates within Chebyshev distance ``radius`` are joined."""
    n = len(coords)
    lab = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if np.max(np.abs(coords[i] - coords[j])) <= radius and lab[i] != lab[j]:
                lab[lab == lab[j]] = lab[i]
    return np.unique(lab, return_inverse=True)[1]


def cluster_plan(g: np.ndarray, psi: np.ndarray, mu: np.ndarray, cand: list[int],
                 labels: np.ndarray, budget: int) -> tuple[list[int], float]:
    """Maximize ``fhat(S) = sum_j f(S & C_j)`` over ``|S| <= budget`` exactly.

    Per cluster, the best subset of each size is found by enumeration; a knapsack over
    clusters combines them. Returns the set and its exact gain ``f``.
    """
    clusters = [[cand[i] for i in np.flatnonzero(labels == c)] for c in np.unique(labels)]
    tables = []
    for cl in clusters:
        best = [(0.0, ())]
        for b in range(1, min(budget, len(cl)) + 1):
            best.append(max(((set_gain(g, psi, psi, mu, list(t)), t) for t in combinations(cl, b)),
                            key=lambda z: z[0]))
        tables.append(best)
    # dp[b] = (value, chosen) using clusters so far with total size b
    dp = {0: (0.0, ())}
    for tab in tables:
        new = {}
        for b, (v, sel) in dp.items():
            for k, (w, t) in enumerate(tab):
                if b + k <= budget and (b + k not in new or v + w > new[b + k][0]):
                    new[b + k] = (v + w, sel + t)
        dp = new
    _, sel = max(dp.values(), key=lambda z: z[0])
    return list(sel), set_gain(g, psi, psi, mu, list(sel))
