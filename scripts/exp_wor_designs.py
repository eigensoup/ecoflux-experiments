"""Without-replacement one-site designs and the variance certificate (Proposition prop:wor).

Part 1: conditional Poisson sampling (product measure conditioned on size, strongly Rayleigh) is checked
against E[I I^T] <= diag(f) + (1 - 1/R) f f^T on random marginals; the systematic split is the contrast.
Part 2 (needs cvxpy): the smallest support of a certified design with uniform marginals, found by
reweighted-l1 SDP feasibility (an upper bound on the minimum).

Usage: ``uv run --with cvxpy python exp_wor_designs.py``
"""

import itertools

import numpy as np


def subsets(k: int, R: int) -> np.ndarray:
    """Indicator matrix of all R-subsets of k destinations."""
    subs = list(itertools.combinations(range(k), R))
    M = np.zeros((len(subs), k))
    for j, S in enumerate(subs):
        M[j, list(S)] = 1
    return M


def conditional_poisson(f: np.ndarray, R: int, iters: int = 3000):
    """Conditional Poisson design with inclusion probabilities f (fixed-point fit of the odds)."""
    M = subsets(len(f), R)
    lw = np.log(f / (1 - f))
    for _ in range(iters):
        z = M @ lw
        p = np.exp(z - z.max())
        p /= p.sum()
        lw += np.log(f / (p @ M))
    return M, p


def certificate_gap(M, p, f, R) -> float:
    """Smallest eigenvalue of diag(f) + (1 - 1/R) f f^T - E[I I^T]; >= 0 means certified."""
    E2 = (M * p[:, None]).T @ M
    return float(np.linalg.eigvalsh(np.diag(f) + (1 - 1 / R) * np.outer(f, f) - E2).min())


def min_support(f, R, seeds=4, rounds=20) -> int:
    """Smallest certified support found by reweighted-l1 SDP feasibility."""
    import cvxpy as cp
    M = subsets(len(f), R)
    B = np.diag(f) + (1 - 1 / R) * np.outer(f, f)
    best = len(M)
    for seed in range(seeds):
        w = np.random.default_rng(seed).uniform(0.5, 1.5, len(M))
        for _ in range(rounds):
            mu = cp.Variable(len(M), nonneg=True)
            E2 = sum(mu[j] * np.outer(M[j], M[j]) for j in range(len(M)))
            cp.Problem(cp.Minimize(w @ mu), [M.T @ mu == f, cp.sum(mu) == 1, B - E2 >> 0]).solve(
                solver=cp.SCS, eps=1e-9, max_iters=20000)
            w = 1 / (mu.value + 1e-4)
        best = min(best, int((mu.value > 1e-5).sum()))
    return best


def main() -> None:
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(4000):
        k = int(rng.integers(3, 10))
        R = int(rng.integers(1, k))
        f = rng.dirichlet(np.ones(k) * rng.choice([0.3, 1, 5])) * R
        if f.max() >= 0.999 or f.min() < 1e-3:
            continue
        M, p = conditional_poisson(f, R)
        if np.abs(p @ M - f).max() < 1e-6:
            gaps.append(certificate_gap(M, p, f, R))
    print(f"conditional Poisson: {len(gaps)} random designs (k <= 9), smallest certificate eigenvalue {min(gaps):.1e}")
    M = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], float)
    print(f"systematic split, f = (1/2,1/2,1/2,1/2): certificate eigenvalue "
          f"{certificate_gap(M, np.array([.5, .5]), np.full(4, .5), 2):.2f}")
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        print("cvxpy not installed; skipping minimal support")
        return
    for k in range(4, 9):
        for R in (2, 3):
            if R < k:
                print(f"uniform marginals k={k} R={R}: smallest certified support found {min_support(np.full(k, R / k), R)}"
                      f" of {len(subsets(k, R))}; floor(k^2/4) = {k * k // 4}", flush=True)


if __name__ == "__main__":
    main()
