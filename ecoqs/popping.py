"""Vectorized synchronous cycle popping with explicit, coupled arrow stacks.

Arrow ``k`` of vertex ``u`` is decided by a stored pair ``(dir_k(u), V_k(u))``: it points to the
neighbour in direction ``dir`` if that neighbour is inside the box and ``V < (1 - q) p_nb``, and to
the root otherwise. With the stack fixed, raising ``p`` or lowering ``q`` turns root arrows into
neighbour arrows and never the reverse: a monotone coupling across landscapes.

Cycles are found by pointer doubling: for ``N >= n`` the image of ``f^N`` is exactly the set of
vertices on cycles (plus the root).
"""

import numpy as np

DIRS8 = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])


class Stacks:
    def __init__(self, size: int, depth: int, rng: np.random.Generator) -> None:
        n = size * size
        self.size, self.depth = size, depth
        self.dir = rng.integers(0, 8, (depth, n))
        self.v = rng.random((depth, n))


def arrows_at(st: Stacks, level: np.ndarray, p: np.ndarray, q: float) -> np.ndarray:
    """Arrow targets (``n`` = root) of every vertex at its current stack ``level``."""
    size = st.size
    n = size * size
    idx = np.arange(n)
    d = st.dir[level, idx]
    r = idx // size + DIRS8[d, 0]
    c = idx % size + DIRS8[d, 1]
    inside = (r >= 0) & (r < size) & (c >= 0) & (c < size)
    tgt = np.where(inside, r.clip(0, size - 1) * size + c.clip(0, size - 1), n)
    pv = np.where(inside, p.ravel()[np.minimum(tgt, n - 1)], 0.0)
    return np.where(st.v[level, idx] < (1.0 - q) * pv, tgt, n)


def cycle_vertices(f: np.ndarray) -> np.ndarray:
    """Boolean mask of vertices on cycles of ``f`` (``f[n] = n`` is the root)."""
    n1 = len(f)
    g = f.copy()
    m = 1
    while m < n1:
        g = g[g]
        m *= 2
    on = np.zeros(n1, bool)
    on[g] = True
    on[-1] = False
    return on[:-1]


def pop(st: Stacks, p: np.ndarray, q: float, max_rounds: int | None = None):
    """Synchronous popping; returns depth and the round at which each vertex became rooted."""
    n = st.size**2
    level = np.zeros(n, dtype=np.int64)
    tau = np.full(n, -1)
    rounds = 0
    while True:
        f = np.append(arrows_at(st, level, p, q), n)
        cyc = cycle_vertices(f)
        # rooted = vertices whose orbit reaches the root
        g = f.copy()
        m = 1
        while m < n + 1:
            g = g[g]
            m *= 2
        rooted = g[:-1] == n
        tau[(tau < 0) & rooted] = rounds
        if not cyc.any():
            return rounds, tau
        if max_rounds is not None and rounds >= max_rounds:
            return rounds, tau
        level[cyc] += 1
        if level.max() >= st.depth:
            raise RuntimeError("stack exhausted")
        rounds += 1
