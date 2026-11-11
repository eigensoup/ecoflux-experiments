"""A matrix-free conjugate-gradient solver for the killed EcoScape network.

The operator is ``(A phi)_u = w_u phi_u - sum_k c_k(u) phi_{u + DIRS[k]}`` with
``c_k(u) = (1 - q) / 8 * p_u * p_{u + DIRS[k]}``. It is symmetric positive definite on the
active pixels, so Jacobi-preconditioned conjugate gradients applies. Each iteration is one
8-neighbour stencil sweep, the same GPU primitive as a walker step.
"""

import numpy as np
import torch

from .network import DIRS, neighbour_values
from .walkers import shift_to_target


class StencilOperator:
    """The matrix ``W - C`` as a stencil on an ``H x W`` grid."""

    def __init__(self, p: np.ndarray, q: float, device: str = "cpu",
                 dtype: torch.dtype = torch.float64) -> None:
        """Precompute weights and conductances."""
        self.device = torch.device(device)
        self.dtype = dtype
        self.w = torch.as_tensor(p, device=self.device, dtype=dtype)
        self.c = torch.as_tensor(
            np.stack([(1.0 - q) / 8.0 * p * neighbour_values(p, dr, dc) for dr, dc in DIRS]),
            device=self.device, dtype=dtype)
        self.active = self.w > 0

    def apply(self, phi: torch.Tensor) -> torch.Tensor:
        """Return ``(W - C) phi``."""
        out = self.w * phi
        for k, (dr, dc) in enumerate(DIRS):
            # phi at u + DIRS[k], aligned at u.
            out = out - self.c[k] * shift_to_target(phi, -dr, -dc)
        return out * self.active


def conjugate_gradient(op: StencilOperator, s: np.ndarray, rtol: float = 1e-8,
                       max_iter: int = 100_000) -> tuple[np.ndarray, int]:
    """Solve ``(W - C) phi = s`` to relative residual ``rtol``; return ``phi`` and iterations."""
    b = torch.as_tensor(s, device=op.device, dtype=op.dtype) * op.active
    inv_diag = torch.where(op.active, 1.0 / op.w.clamp_min(1e-300), torch.zeros_like(op.w))
    x = torch.zeros_like(b)
    r = b.clone()
    z = inv_diag * r
    d = z.clone()
    rz = torch.sum(r * z)
    bnorm = torch.linalg.vector_norm(b)
    iterations = 0
    while iterations < max_iter and torch.linalg.vector_norm(r) > rtol * bnorm:
        ad = op.apply(d)
        alpha = rz / torch.sum(d * ad)
        x = x + alpha * d
        r = r - alpha * ad
        z = inv_diag * r
        rz_new = torch.sum(r * z)
        d = z + (rz_new / rz) * d
        rz = rz_new
        iterations += 1
    return x.cpu().numpy(), iterations
