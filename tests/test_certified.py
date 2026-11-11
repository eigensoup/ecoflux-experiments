"""Checks for the certified solvers against the exact sparse solve."""

import numpy as np

from ecoqs.certified import Normalized, certified_cg, multishift_cg
from ecoqs.network import solve_exact, synthetic_landscape


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    """Relative Euclidean error."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_certified_cg_bound_holds() -> None:
    """The certified bound is at most eps, and the true error is below the bound."""
    p, h = synthetic_landscape(40, 40, seed=5)
    q = 1.5 / 10.0**2
    exact = solve_exact(p, q, h)
    op = Normalized(p)
    sol = certified_cg(op, op.rhs(h), q, eps=1e-6)
    x_true = np.sqrt(p) * exact.phi
    err = rel_err(sol.x.numpy(), x_true)
    assert sol.certified_rel_error <= 1.01e-6
    assert err <= sol.certified_rel_error
    # The certificate is a norm bound; pixel-wise relative error on tiny values is not covered.
    assert rel_err(op.phi(sol.x), exact.phi) < 1e-4


def test_multishift_matches_separate_solves() -> None:
    """Multi-shift CG returns every system's solution, each within its certified bound."""
    p, h = synthetic_landscape(40, 40, seed=6)
    ds = [5.0, 10.0, 20.0]
    qs = [1.5 / d**2 for d in ds]
    op = Normalized(p)
    solves, sweeps = multishift_cg(op, op.rhs(h), qs, eps=1e-6)
    for q, sol in zip(qs, solves):
        exact = solve_exact(p, q, h)
        x_true = np.sqrt(p) * exact.phi
        err = rel_err(sol.x.numpy(), x_true)
        assert err <= max(sol.certified_rel_error, 1e-12)
        assert sol.certified_rel_error <= 1.01e-6
    single = certified_cg(op, op.rhs(h), min(qs), eps=1e-6)
    # One multi-shift run costs about one solve of the hardest system.
    assert sweeps <= single.iterations + 5
