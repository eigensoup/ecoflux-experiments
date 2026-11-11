"""Depth of synchronous cycle popping on the open box (p = 1), at larger sizes.

By Theorem ``thm:popping-monotone`` the open box is the worst landscape, so Problem
``prob:depth``(a) is about this case only. Arrows are drawn lazily (no coupling needed);
killing ``q = 1.5 / d^2``; a neighbour outside the box is the root.

Reports the mean depth ``D`` and ``D / (d ln(L/d))`` and ``D / (d ln L)`` for each ``(L, d)``,
and the mean round by which half the vertices are rooted (the "bulk" time).

Usage: ``uv run python -u exp_popping_scaling.py``
"""

import numpy as np

from ecoqs.popping import DIRS8, cycle_vertices


def draw(idx: np.ndarray, size: int, q: float, rng) -> np.ndarray:
    n = size * size
    d = rng.integers(0, 8, len(idx))
    r = idx // size + DIRS8[d, 0]
    c = idx % size + DIRS8[d, 1]
    inside = (r >= 0) & (r < size) & (c >= 0) & (c < size) & (rng.random(len(idx)) >= q)
    return np.where(inside, r.clip(0, size - 1) * size + c.clip(0, size - 1), n)


def run(size: int, q: float, rng) -> tuple[int, int]:
    n = size * size
    f = np.append(draw(np.arange(n), size, q, rng), n)
    rounds, half = 0, None
    while True:
        g = f.copy()
        m = 1
        while m < n + 1:
            g = g[g]
            m *= 2
        if half is None and np.mean(g[:-1] == n) >= 0.5:
            half = rounds
        cyc = np.flatnonzero(cycle_vertices(f))
        if len(cyc) == 0:
            return rounds, half
        f[cyc] = draw(cyc, size, q, rng)
        rounds += 1


def main() -> None:
    rng = np.random.default_rng(20261109)
    print("L\td\ttrials\tD\tsd\tD/(d ln(L/d))\tD/(d ln L)\thalf-rooted round/d")
    for size in (64, 128, 256, 512, 1024):
        for d in (2, 4, 8, 16, 32, 64):
            if d > size / 8:
                continue
            trials = 20 if size <= 256 else (8 if size == 512 else 4)
            res = [run(size, 1.5 / d**2, rng) for _ in range(trials)]
            D = np.array([r[0] for r in res], float)
            H = np.array([r[1] for r in res], float)
            print(f"{size}\t{d}\t{trials}\t{D.mean():.1f}\t{D.std():.1f}\t{D.mean() / (d * np.log(size / d)):.3f}\t"
                  f"{D.mean() / (d * np.log(size)):.3f}\t{H.mean() / d:.3f}", flush=True)


if __name__ == "__main__":
    main()
