"""Dense checks for Section `sec:moments` (fluctuations by conjugate gradients).

1. Moment recursion and Bernoulli-seeding cumulants against Monte Carlo (corridor).
2. Variance-map identity, probing bound (Proposition prop:probing) and Gaussian
   probes (Proposition prop:hutchinson) on a 24x24 landscape with q = 0.05.
Run: uv run python exp_moments.py
"""
from math import comb

import numpy as np


def corridor_check(rng):
    n, q = 6, 0.2
    p = rng.uniform(0.5, 1, n)
    adj = np.zeros((n, n))
    for i in range(n):
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                adj[i, j] = 1
    Q = 0.5 * (1 - q) * adj * p[None, :]
    G = np.linalg.inv(np.eye(n) - Q)
    f, s = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    m = {0: np.ones(n)}
    for k in (1, 2, 3):
        r = f**k + sum(comb(k, j) * f**j * (Q @ m[k - j]) for j in range(1, k))
        m[k] = G @ r
    mu = np.sum(s * m[1])
    var = np.sum(s * m[2] - (s * m[1]) ** 2)
    k3 = np.sum(s * m[3] - 3 * (s * m[1]) * (s * m[2]) + 2 * (s * m[1]) ** 3)
    T = 200_000
    tot = np.zeros(T)
    for x in range(n):
        alive = rng.random(T) < s[x]
        a, pos = np.zeros(T), np.full(T, x)
        while alive.any():
            a[alive] += f[pos[alive]]
            nxt = pos + np.where(rng.random(T) < 0.5, -1, 1)
            ok = alive & (nxt >= 0) & (nxt < n)
            surv = ok & (rng.random(T) < (1 - q) * p[np.clip(nxt, 0, n - 1)])
            pos, alive = np.where(surv, nxt, pos), surv
        tot += a
    c = tot - tot.mean()
    print("corridor: formula vs Monte Carlo (200k realizations)")
    print(f"  mean {mu:.4f} {tot.mean():.4f}")
    print(f"  var  {var:.4f} {tot.var():.4f}")
    print(f"  k3   {k3:.4f} {(c**3).mean():.4f}")


def lattice_check(rng):
    n, q = 24, 0.05
    P = rng.uniform(0.3, 1, (n, n))
    N = n * n
    idx = lambda i, j: i * n + j  # noqa: E731
    C = np.zeros((N, N))
    for i in range(n):
        for j in range(n):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if (di, dj) != (0, 0) and 0 <= i + di < n and 0 <= j + dj < n:
                        C[idx(i, j), idx(i + di, j + dj)] = (1 - q) / 8 * P[i, j] * P[i + di, j + dj]
    w = P.ravel()
    A = np.diag(w) - C
    Q = C / w[:, None]
    G = np.linalg.inv(np.eye(N) - Q)
    s = rng.uniform(0, 1, N)
    psi, gd, tau = s @ G, np.diag(G), (s**2) @ (G**2)
    direct = np.array([np.sum(s * G[:, y] * (2 * gd[y] - 1) - (s * G[:, y]) ** 2) for y in range(N)])
    print("lattice 24x24, q = 0.05")
    print(f"  variance-map identity, max error {np.abs(psi * (2 * gd - 1) - tau - direct).max():.1e}")
    Ah = A / np.sqrt(np.outer(w, w))
    Ai = np.linalg.inv(Ah)
    rho = (np.sqrt(2 - q) - np.sqrt(q)) / (np.sqrt(2 - q) + np.sqrt(q))
    for k in (4, 8, 12):
        est = np.zeros(N)
        for a1 in range(k):
            for a2 in range(k):
                mask = np.zeros(N, bool)
                for i in range(a1, n, k):
                    for j in range(a2, n, k):
                        mask[idx(i, j)] = True
                est[mask] = (Ai @ mask.astype(float))[mask]
        err = est - gd
        bound = 16 / q * rho**k / (1 - rho**k) ** 2
        print(f"  probing k={k:2d}: error in [{err.min():.1e}, {err.max():.1e}], bound {bound:.1f}")
    R, delta = 400, 0.1
    acc = np.zeros(N)
    for _ in range(R):
        z = rng.standard_normal(N)
        acc += (w * np.linalg.solve(A, s * z)) ** 2
    print(f"  Gaussian probes R={R}: max relative error {np.abs(acc / R / tau - 1).max():.2f},"
          f" guaranteed {np.sqrt(16 * np.log(2 * N / delta) / R):.2f} (delta={delta})")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    corridor_check(rng)
    lattice_check(rng)
