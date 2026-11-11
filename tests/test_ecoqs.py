"""Small correctness checks for the numerics package."""

import numpy as np
import torch

from ecoqs.network import net_flux, solve_exact, synthetic_landscape
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.walkers import Simulator, Uniforms


def test_cg_matches_direct_solve() -> None:
    """Stencil conjugate gradients reproduces the sparse direct solve."""
    p, h = synthetic_landscape(20, 20, seed=0)
    q = 1.0 / 25.0
    exact = solve_exact(p, q, h)
    phi, _ = conjugate_gradient(StencilOperator(p, q), h, rtol=1e-12)
    assert np.allclose(phi, exact.phi, atol=1e-9)


def test_visit_equation() -> None:
    """Exact visits solve the visit equation psi = s + Q^T psi (Proposition walk-current)."""
    p, h = synthetic_landscape(16, 16, seed=1)
    q = 1.0 / 16.0
    exact = solve_exact(p, q, h)
    inflow = np.zeros_like(exact.visits)
    for k, (dr, dc) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1),
                                  (1, -1), (1, 0), (1, 1)]):
        move = exact.crossings[k]
        target = np.zeros_like(move)
        rs = slice(max(0, -dr), 16 - max(0, dr))
        cs = slice(max(0, -dc), 16 - max(0, dc))
        rt = slice(max(0, dr), 16 - max(0, -dr))
        ct = slice(max(0, dc), 16 - max(0, -dc))
        target[rt, ct] = move[rs, cs]
        inflow += target
    assert np.allclose(exact.visits, h * (p > 0) + inflow, atol=1e-10)


def test_splits_conserve_walkers() -> None:
    """Every scheme moves exactly the walkers present."""
    p, _ = synthetic_landscape(12, 12, seed=2)
    sim = Simulator(p, 0.05)
    n = torch.randint(0, 50, (3, 12, 12), dtype=torch.float64) * sim.active
    for scheme in ("independent", "residual", "systematic"):
        for rng in ("torch", "hash"):
            gen = torch.Generator().manual_seed(0)
            moves, _ = sim.split(n, scheme, Uniforms(rng, gen, sim.device, sim.dtype))
            assert torch.all(moves >= 0)
            assert torch.allclose(moves.sum(1), n)


def test_residual_mean_flux_close_to_exact() -> None:
    """Residual splitting's mean net flux is close to the exact current."""
    p, h = synthetic_landscape(12, 12, seed=3)
    q = 1.0 / 16.0
    exact = solve_exact(p, q, h)
    res = Simulator(p, q).run(h, 50, 200, "residual", rng="hash", seed=4)
    flux = net_flux(res.crossings)
    target = exact.net_flux()
    strong = np.abs(target) > 0.05 * np.abs(target).max()
    se = flux.std(0, ddof=1) / np.sqrt(flux.shape[0])
    z = (flux.mean(0) - target)[strong] / se[strong]
    # Unbiased: z-scores on well-visited edges look standard normal.
    assert np.mean(np.abs(z) > 3) < 0.02
    assert np.abs(z).max() < 6


def test_rotor_is_deterministic_and_close():
    """Rotor splitting: identical replicates, bounded deficits, error falling like 1/N."""
    from ecoqs.network import solve_exact, synthetic_landscape
    from ecoqs.walkers import Simulator

    p, h = synthetic_landscape(16, 16, 5)
    q = 1.0 / 16.0
    exact = solve_exact(p, q, h)
    sim = Simulator(p, q)
    errors = []
    for n in (16, 256):
        res = sim.run(h, n, 2, "rotor")
        assert np.array_equal(res.visits[0], res.visits[1])
        assert sim.max_deficit < 8.0
        errors.append(np.abs(res.visits[0] - exact.visits).sum() / exact.visits.sum())
    assert errors[1] < errors[0] / 4
