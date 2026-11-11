"""Restoration with a guarantee: cluster decomposition (note, Theorem ``thm:restoration-clusters``).

For candidates ``C`` split into clusters, ``fhat(S) = sum_j f(S & C_j)`` satisfies
``fhat <= f <= fhat / (1 - eta)`` with ``eta = rho(A_0^{-1} E) < 1``. Maximizing ``fhat`` exactly
(enumeration inside clusters, knapsack across) is then a ``(1 - eta)``-approximation.

1. Bound check on random sets and random clusterings.
2. The gap example where greedy reaches 0.54 of the optimum.
3. North Carolina crops (as in ``exp_restoration.py``), clusters by single linkage.

Usage: ``uv run python -u exp_restoration_clusters.py [US-Conform root]``
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.restoration import best_subset, cluster_eta, cluster_plan, greedy, linkage, set_gain
from exp_restoration import gap_landscape, setup, synthetic_landscape


def coords_of(index: np.ndarray, cand: list[int]) -> np.ndarray:
    rc = {int(index[r, c]): (r, c) for r, c in zip(*np.nonzero(index >= 0))}
    return np.array([rc[u] for u in cand])


def bound_check(rng) -> None:
    p, h = synthetic_landscape(24, 24, seed=3)
    _, g, s, mu, _ = setup(p, h, 1.5 / 6.0**2)
    psi = g @ s
    pool = np.flatnonzero(mu > 1 + 1e-9)
    worst_lo, worst_hi, n = np.inf, np.inf, 0
    for _ in range(300):
        cand = [int(u) for u in rng.choice(pool, 12, replace=False)]
        lab = rng.integers(0, 4, 12)
        eta = cluster_eta(g, mu, cand, lab)
        for _ in range(5):
            S = [i for i in range(12) if rng.random() < 0.5]
            if not S:
                continue
            f = set_gain(g, psi, psi, mu, [cand[i] for i in S])
            fh = sum(set_gain(g, psi, psi, mu, [cand[i] for i in S if lab[i] == c]) for c in range(4))
            worst_lo = min(worst_lo, (f - fh) / f)
            worst_hi = min(worst_hi, (fh / (1 - eta) - f) / f)
            n += 1
    print(f"[1] {n} random (set, clustering) pairs: min (f - fhat)/f = {worst_lo:.2e}, "
          f"min (fhat/(1-eta) - f)/f = {worst_hi:.2e}  (both must be >= 0)")


def gap(rng) -> None:
    q = 1.5 / 12.0**2
    p, h, decoys = gap_landscape(2, 0.1, 0.1)
    _, g, s, mu, index = setup(p, h, q)
    psi = g @ s
    cross = [int(index[r, c]) for r in range(6, 9) for c in range(10, 12)]
    cand = cross + [int(index[r, c]) for r, c in decoys]
    budget = len(cross)
    _, gval = greedy(g, s, mu, cand, budget)
    _, oval = best_subset(g, s, mu, cand, budget)
    xy = coords_of(index, cand)
    print(f"[2] gap example: greedy / optimum {gval / oval:.3f}")
    for r in (1, 2, 3, 6):
        lab = linkage(xy, r)
        eta = cluster_eta(g, mu, cand, lab)
        _, val = cluster_plan(g, psi, mu, cand, lab, budget)
        print(f"    linkage radius {r}: {lab.max() + 1} clusters, largest {np.bincount(lab).max()}, "
              f"eta {eta:.2e}, guarantee {1 - eta:.3f}, cluster plan / optimum {val / oval:.4f}")


def crops(root: Path, rng) -> None:
    from ecoqs.arm_b import load_state

    p_full, h_full, _, _ = load_state(root / "pilwoo" / "US-NC", 1.0)
    d, size, budget, ncand = 10.5, 40, 4, 22
    q = 1.5 / d**2
    rows = []
    while len(rows) < 12:
        r = int(rng.integers(0, p_full.shape[0] - size))
        c = int(rng.integers(0, p_full.shape[1] - size))
        p, h = p_full[r : r + size, c : c + size], h_full[r : r + size, c : c + size]
        if not (0.05 < (h > 0).mean() < 0.5) or (p > 0).sum() < 0.8 * size * size:
            continue
        _, g, s, mu, index = setup(p, h, q)
        psi = g @ s
        pool = np.flatnonzero(mu > 1.0 + 1e-9)
        alpha = mu[pool] - 1.0
        single = alpha * psi[pool] ** 2 / (1.0 - alpha * g[pool, pool])
        cand = [int(u) for u in pool[np.argsort(-single)[:ncand]]]
        _, gval = greedy(g, s, mu, cand, budget)
        _, oval = best_subset(g, s, mu, cand, budget)
        xy = coords_of(index, cand)
        res = []
        for rad in (2, 4, 8):
            lab = linkage(xy, rad)
            if np.bincount(lab).max() > 14:
                res.append((rad, np.nan, np.nan, np.bincount(lab).max()))
                continue
            eta = cluster_eta(g, mu, cand, lab)
            _, val = cluster_plan(g, psi, mu, cand, lab, budget)
            res.append((rad, eta, val / oval, np.bincount(lab).max()))
        rows.append((gval / oval, res))
    print(f"[3] pilwoo/US-NC, 12 crops {size}x{size}, d={d}, budget {budget}, top {ncand} candidates")
    print(f"    greedy / optimum: min {min(x[0] for x in rows):.4f}")
    for k, rad in enumerate((2, 4, 8)):
        eta = np.array([x[1][k][1] for x in rows])
        rat = np.array([x[1][k][2] for x in rows])
        big = np.array([x[1][k][3] for x in rows])
        ok = ~np.isnan(eta)
        print(f"    radius {rad}: run on {ok.sum()}/12 (largest cluster <= 14); eta median {np.median(eta[ok]):.2e}, "
              f"max {eta[ok].max():.2e}; plan / optimum min {rat[ok].min():.4f}, "
              f"guarantee 1 - eta min {1 - eta[ok].max():.4f}; largest cluster median {int(np.median(big))}")


def main() -> None:
    rng = np.random.default_rng(0)
    bound_check(rng)
    gap(rng)
    if len(sys.argv) > 1:
        crops(Path(sys.argv[1]).expanduser(), rng)


if __name__ == "__main__":
    main()
