"""Tail of the rooting time of one vertex on the open box, on the scale d.

If P(tau(v) > t) <= C exp(-c t / d) uniformly, a union bound gives E D = O(d log L), the
upper half of Problem ``prob:depth``(a). This measures the empirical tail of tau over interior
vertices (at distance >= 2d from the boundary) and fits its exponential rate in t / d.

Usage: ``uv run python -u exp_popping_tail.py``
"""

import numpy as np

from ecoqs.popping import cycle_vertices
from exp_popping_scaling import draw


def taus(size: int, q: float, rng) -> np.ndarray:
    n = size * size
    f = np.append(draw(np.arange(n), size, q, rng), n)
    tau = np.full(n, -1)
    r = 0
    while True:
        g = f.copy()
        m = 1
        while m < n + 1:
            g = g[g]
            m *= 2
        tau[(tau < 0) & (g[:-1] == n)] = r
        cyc = np.flatnonzero(cycle_vertices(f))
        if len(cyc) == 0:
            return tau
        f[cyc] = draw(cyc, size, q, rng)
        r += 1


def main() -> None:
    rng = np.random.default_rng(7)
    size = 512
    print(f"L = {size}; interior vertices at distance >= 2d from the boundary")
    print("d\tP(tau>d)\tP(tau>2d)\tP(tau>3d)\tP(tau>4d)\tfitted rate c in P ~ exp(-c t/d)\tmax tau / d")
    for d in (4, 8, 16, 32):
        allt = []
        mx = []
        for _ in range(6 if d < 32 else 4):
            t = taus(size, 1.5 / d**2, rng).reshape(size, size)
            b = 2 * d
            allt.append(t[b:-b, b:-b].ravel())
            mx.append(t.max())
        t = np.concatenate(allt) / d
        ps = [np.mean(t > k) for k in (1, 2, 3, 4)]
        grid = np.linspace(1.0, t.max(), 30)
        surv = np.array([np.mean(t > x) for x in grid])
        ok = surv > 1e-5
        rate = -np.polyfit(grid[ok], np.log(surv[ok]), 1)[0]
        print(f"{d}\t" + "\t".join(f"{x:.2e}" for x in ps) + f"\t{rate:.2f}\t{np.mean(mx) / d:.2f}", flush=True)


if __name__ == "__main__":
    main()
