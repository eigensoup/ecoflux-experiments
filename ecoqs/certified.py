"""Certified solvers for the killed EcoScape network (note, Section ``sec:solvers``).

The normalized system is ``(I - (1 - q) S0) x = b``. Here ``S0_uv = sqrt(p_u p_v) / 8`` for
neighbours (no ``q``), ``x = sqrt(w) phi`` and ``b = s / sqrt(w)`` on active pixels. Its
eigenvalues lie in ``[q, 2 - q]`` (Lean: ``normalized_quad_bounds``).

* ``certified_cg``: CG with the certified stop ``||x - x*|| <= ||r|| / q``
  (Lean: ``certified_error``).
* ``multishift_cg``: one Krylov run for several killing rates at once
  (Lean: ``krylov_shift``). The shifted systems ``(sigma_k I - S0) y_k = b`` with
  ``sigma_k = 1 / (1 - q_k)`` share Krylov spaces; ``x_k = y_k / (1 - q_k)``.
* ``certified_border``: the tile border ``m`` with ``2 rho^m / q <= eps``
  (Lean: ``solution_decay``).
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from .network import DIRS, neighbour_values
from .walkers import shift_to_target


class Normalized:
    """The operator ``S0`` and the scaling between ``phi`` and ``x``."""

    def __init__(self, p: np.ndarray, device: str = "cpu",
                 dtype: torch.dtype = torch.float64) -> None:
        """Precompute ``S0`` coefficients for the 8 directions."""
        self.device = torch.device(device)
        self.dtype = dtype
        sqrt_p = np.sqrt(np.clip(p, 0.0, None))
        self.coef = torch.as_tensor(
            np.stack([sqrt_p * neighbour_values(sqrt_p, dr, dc) / 8.0 for dr, dc in DIRS]),
            device=self.device, dtype=dtype)
        self.sqrt_w = torch.as_tensor(sqrt_p, device=self.device, dtype=dtype)
        self.active = self.sqrt_w > 0

    def s0(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``S0`` (one 8-neighbour stencil sweep)."""
        out = torch.zeros_like(x)
        for k, (dr, dc) in enumerate(DIRS):
            out = out + self.coef[k] * shift_to_target(x, -dr, -dc)
        return out

    def rhs(self, s: np.ndarray) -> torch.Tensor:
        """Return ``b = s / sqrt(w)`` on active pixels."""
        st = torch.as_tensor(s, device=self.device, dtype=self.dtype)
        return torch.where(self.active, st / self.sqrt_w.clamp_min(1e-300), torch.zeros_like(st))

    def phi(self, x: torch.Tensor) -> np.ndarray:
        """Return the voltage ``phi = x / sqrt(w)``."""
        out = torch.where(self.active, x / self.sqrt_w.clamp_min(1e-300), torch.zeros_like(x))
        return out.cpu().numpy()


@dataclass
class Solve:
    """Result of a certified solve."""

    x: torch.Tensor
    iterations: int
    certified_rel_error: float
    """Proven bound on ``||x - x*|| / ||x*||`` from the final, recomputed residual."""


def certified_bound(residual_norm: float, x_norm: float, q: float) -> float:
    """Relative error bound from ``||x - x*|| <= ||r|| / q`` and the triangle inequality."""
    absolute = residual_norm / q
    return absolute / max(x_norm - absolute, 1e-300) if x_norm > absolute else math.inf


def certified_cg(op: Normalized, b: torch.Tensor, q: float, eps: float,
                 max_iter: int = 100_000) -> Solve:
    """CG on ``(I - (1 - q) S0) x = b``, stopped when the certified relative error is ``<= eps``."""

    def apply(v: torch.Tensor) -> torch.Tensor:
        return v - (1.0 - q) * op.s0(v)

    x = torch.zeros_like(b)
    r = b.clone()
    d = r.clone()
    rr = torch.sum(r * r)
    iterations = 0
    while iterations < max_iter:
        bound = certified_bound(float(torch.sqrt(rr)), float(torch.linalg.vector_norm(x)), q)
        if iterations > 0 and bound <= eps:
            break
        ad = apply(d)
        alpha = rr / torch.sum(d * ad)
        x = x + alpha * d
        r = r - alpha * ad
        rr_new = torch.sum(r * r)
        d = r + (rr_new / rr) * d
        rr = rr_new
        iterations += 1
    true_r = float(torch.linalg.vector_norm(apply(x) - b))
    return Solve(x=x, iterations=iterations,
                 certified_rel_error=certified_bound(true_r, float(torch.linalg.vector_norm(x)), q))


def multishift_cg(op: Normalized, b: torch.Tensor, qs: list[float], eps: float,
                  max_iter: int = 100_000) -> tuple[list[Solve], int]:
    """Solve ``(I - (1 - q_k) S0) x_k = b`` for all ``q_k`` with one Krylov sequence.

    The seed is the smallest ``q`` (hardest system). Each shifted residual is ``zeta_k r``,
    so each system has its own certified stop. Returns the solves and the stencil sweeps used.
    """
    sigmas = [1.0 / (1.0 - q) for q in qs]
    seed = int(np.argmin(qs))
    sig_s = sigmas[seed]

    def apply_seed(v: torch.Tensor) -> torch.Tensor:
        return sig_s * v - op.s0(v)

    n = len(qs)
    x = [torch.zeros_like(b) for _ in range(n)]
    p = [b.clone() for _ in range(n)]
    r = b.clone()
    rr = float(torch.sum(r * r))
    zeta = [1.0] * n
    zeta_old = [1.0] * n
    alpha_old, beta_old = 1.0, 0.0
    active = [True] * n
    sweeps = 0
    while sweeps < max_iter and any(active):
        ap = apply_seed(p[seed])
        alpha = rr / float(torch.sum(p[seed] * ap))
        zeta_new = [0.0] * n
        for k in range(n):
            if not active[k]:
                continue
            denom = (alpha * beta_old * (zeta_old[k] - zeta[k])
                     + zeta_old[k] * alpha_old * (1.0 - (sigmas[seed] - sigmas[k]) * alpha))
            zeta_new[k] = zeta[k] * zeta_old[k] * alpha_old / denom
            x[k] = x[k] + (alpha * zeta_new[k] / zeta[k]) * p[k]
        r = r - alpha * ap
        rr_new = float(torch.sum(r * r))
        beta = rr_new / rr
        for k in range(n):
            if not active[k]:
                continue
            beta_k = beta * (zeta_new[k] / zeta[k]) ** 2
            p[k] = zeta_new[k] * r + beta_k * p[k]
            zeta_old[k], zeta[k] = zeta[k], zeta_new[k]
        alpha_old, beta_old, rr = alpha, beta, rr_new
        sweeps += 1
        for k in range(n):
            # Residual of system k for x_k = y_k / (1 - q_k) is |zeta_k| ||r|| / (1 - q_k) ... in
            # the y-variables it is |zeta_k| ||r||, and sigma_k I - S0 >= q_k / (1 - q_k).
            if active[k] and k != seed:
                lam = qs[k] / (1.0 - qs[k])
                yk = float(torch.linalg.vector_norm(x[k]))
                if certified_bound(abs(zeta[k]) * math.sqrt(rr), yk, lam) <= eps:
                    active[k] = False
        lam_s = qs[seed] / (1.0 - qs[seed])
        if certified_bound(math.sqrt(rr), float(torch.linalg.vector_norm(x[seed])), lam_s) <= eps:
            active = [False] * n
    solves = []
    for k, q in enumerate(qs):
        xk = x[k] / (1.0 - q)
        true_r = float(torch.linalg.vector_norm(xk - (1.0 - q) * op.s0(xk) - b))
        solves.append(Solve(x=xk, iterations=sweeps,
                            certified_rel_error=certified_bound(
                                true_r, float(torch.linalg.vector_norm(xk)), q)))
    return solves, sweeps


@dataclass
class Refined:
    """Result of a mixed-precision certified solve."""

    x: torch.Tensor
    """Solution in float64 on the CPU."""
    sweeps: int
    """Low-precision stencil sweeps, summed over refinement steps."""
    steps: int
    certified_rel_error: float
    """Bound from the float64 residual (Lean: ``certified_error``)."""


def refined_solve(op_low: Normalized, op_high: Normalized, s: np.ndarray, q: float, eps: float,
                  inner_eps: float = 1e-2, max_steps: int = 20) -> Refined:
    """Iterative refinement: float64 residuals, low-precision CG corrections.

    The certificate uses the float64 residual, so it is not limited by the low precision.
    """
    b = op_high.rhs(s)

    def apply_high(v: torch.Tensor) -> torch.Tensor:
        return v - (1.0 - q) * op_high.s0(v)

    x = torch.zeros_like(b)
    sweeps = 0
    bound = math.inf
    for step in range(1, max_steps + 1):
        r = b - apply_high(x)
        bound = certified_bound(float(torch.linalg.vector_norm(r)),
                                float(torch.linalg.vector_norm(x)), q)
        if step > 1 and bound <= eps:
            return Refined(x=x, sweeps=sweeps, steps=step - 1, certified_rel_error=bound)
        scale = float(torch.linalg.vector_norm(r))
        r_low = (r / scale).to(device=op_low.device, dtype=op_low.dtype)
        corr = certified_cg(op_low, r_low, q, eps=inner_eps)
        sweeps += corr.iterations
        # MPS has no float64: move to the CPU before changing precision.
        x = x + scale * corr.x.cpu().to(op_high.dtype).to(op_high.device)
    r = b - apply_high(x)
    bound = certified_bound(float(torch.linalg.vector_norm(r)), float(torch.linalg.vector_norm(x)), q)
    return Refined(x=x, sweeps=sweeps, steps=max_steps, certified_rel_error=bound)


def rho(q: float) -> float:
    """Contraction factor for the spectrum ``[q, 2 - q]``."""
    a, b = math.sqrt(q), math.sqrt(2.0 - q)
    return (b - a) / (b + a)


def certified_border(q: float, eps: float) -> int:
    """Smallest ``m`` with ``2 rho^m / q <= eps`` (response to a unit source beyond ``m - 1`` steps)."""
    return math.ceil(math.log(2.0 / (q * eps)) / -math.log(rho(q)))


def certified_sweeps(q: float, eps: float) -> int:
    """Smallest ``m`` with ``2 rho^m <= eps`` (Krylov relative error, Lean: ``krylov_approx``)."""
    return math.ceil(math.log(2.0 / eps) / -math.log(rho(q)))
