"""Rigorous bounds on the depth of synchronous cycle popping (Theorem thm:depth-bounds), against simulation.

Killed EcoScape network on an L x L box, p = 1, killing q = 1.5/d^2, absorbing boundary (as in cycle_popping.py).
Reports, per (L, d):
- the mean depth D;
- the upper bound E D <= ceil(ln|V| / q_*) + 1/q_*  (q_* = min root probability of an arrow = q);
- the per-vertex rooting time: largest observed ratio of P(tau(v) > r) to (1 - q)^r;
- the lower bound (1 - 1/e) floor(ln M / ln(1/r_B)) from M disjoint squares of half-width R (best R),
  where r_B = 1 - 1/g_B(v, v) is the return probability of the walk killed on leaving the square;
- the mean of max_v pops(v), and the mean pops at the centre against g(v, v) - 1 (Marchal).

Usage: ``uv run python -u exp_popping_bounds.py [sizes] [scales] [trials]``
"""

import math
import random
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from cycle_popping import ROOT, draw_arrow, find_cycle_vertices


def run(size: int, q: float, rng: random.Random):
    """Synchronous popping; return depth, pops per vertex, rooting round per vertex."""
    n = size * size
    arrows = [draw_arrow(v, size, q, rng) for v in range(n)]
    pops, rooted, tau = [0] * n, [False] * n, [0] * n
    rounds = 0
    while True:
        cycle = find_cycle_vertices(arrows, rooted)
        for v in range(n):
            if rooted[v] and tau[v] == 0 and rounds > 0:
                tau[v] = rounds
        if not cycle:
            break
        rounds += 1
        for v in cycle:
            arrows[v] = draw_arrow(v, size, q, rng)
            pops[v] += 1
    return rounds, pops, tau


def green_diag(half: int, q: float) -> float:
    """g_B(v, v) at the centre of a (2*half+1)^2 square, walk killed on leaving it."""
    k = 2 * half + 1
    T = sp.identity(k) + sp.diags([np.ones(k - 1)] * 2, [-1, 1])
    Q = (1 - q) / 8 * (sp.kron(T, T) - sp.identity(k * k))
    e = np.zeros(k * k)
    e[(k * k) // 2] = 1.0
    return float(sla.spsolve((sp.identity(k * k) - Q).tocsc(), e)[(k * k) // 2])


def lower_bound(size: int, q: float) -> tuple[float, int]:
    """Best (1 - 1/e) floor(ln M / ln(1/r_B)) over the half-width R of the squares."""
    best = (0.0, 0)
    for half in range(1, size // 2):
        m = (size // (2 * half + 1)) ** 2
        if m < 2:
            break
        g = green_diag(half, q)
        value = (1 - 1 / math.e) * math.floor(math.log(m) / -math.log(1 - 1 / g))
        best = max(best, (value, half))
    return best


def main() -> None:
    sizes = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [32, 64, 128]
    scales = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 4, 8, 16]
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    rng = random.Random(20261107)
    print("L\td\tlower\t(R)\tdepth\tupper\tmaxpops\tcentre pops / (g-1)\tmax_r P(tau>r)/(1-q)^r")
    for size in sizes:
        for d in scales:
            q = 1.5 / d**2
            depths, maxpops, centre, taus = [], [], [], []
            for _ in range(trials):
                D, pops, tau = run(size, q, rng)
                depths.append(D)
                maxpops.append(max(pops))
                centre.append(pops[(size // 2) * size + size // 2])
                taus.extend(tau)
            taus = np.array(taus)
            ratio = max((taus > r).mean() / (1 - q) ** r for r in range(1, int(taus.max()) + 1))
            g = green_diag(size // 2, q) if size <= 128 else float("nan")
            lb, half = lower_bound(size, q)
            ub = math.ceil(math.log(size * size) / q) + 1 / q
            print(f"{size}\t{d}\t{lb:.1f}\t({half})\t{np.mean(depths):.1f}\t{ub:.0f}\t{np.mean(maxpops):.1f}"
                  f"\t{np.mean(centre):.2f} / {g - 1:.2f}\t\t{ratio:.3f}", flush=True)


if __name__ == "__main__":
    main()
