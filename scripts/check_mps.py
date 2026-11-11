"""Check that torch can use the Apple GPU (MPS), and time the stencil CG solver on it."""

import time

import numpy as np
import torch

from ecoqs.network import solve_exact, synthetic_landscape
from ecoqs.solvers import StencilOperator, conjugate_gradient


def main() -> None:
    """Report MPS availability and compare CPU and MPS conjugate-gradient timings."""
    print("mps available:", torch.backends.mps.is_available())
    size, d = 256, 16.0
    q = 1.0 / d**2
    p, h = synthetic_landscape(size, size, seed=3)
    exact = solve_exact(p, q, h)
    for device, dtype in [("cpu", torch.float64), ("mps", torch.float32)]:
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        op = StencilOperator(p, q, device=device, dtype=dtype)
        conjugate_gradient(op, h, rtol=1e-4)  # Warm-up.
        start = time.perf_counter()
        phi, iterations = conjugate_gradient(op, h, rtol=1e-4)
        elapsed = time.perf_counter() - start
        err = np.abs(phi - exact.phi).sum() / np.abs(exact.phi).sum()
        print(f"{device}: {iterations} iterations, {elapsed:.3f}s, rel. voltage error {err:.1e}")
    for size in (1024, 2048):
        p, h = synthetic_landscape(size, size, seed=3)
        op = StencilOperator(p, q, device="mps", dtype=torch.float32)
        start = time.perf_counter()
        _, iterations = conjugate_gradient(op, h, rtol=1e-4)
        elapsed = time.perf_counter() - start
        print(f"mps {size}x{size}: {iterations} iterations, {elapsed:.2f}s")


if __name__ == "__main__":
    main()
