"""Arm B: current of the killed EcoScape network on the published state rasters.

For one species and state:

* permeability ``p`` is ``terrain.tif`` mapped through ``transmission_refined_1.csv``, with
  ``p = 1`` on habitat (the published runs use no extra exponent);
* sources are the habitat pixels;
* killing is ``q = 1.5 / d**2``, so that the root-mean-square dispersal of a walker is ``d``
  pixels (note, Lemma ``lem:diffusive``);
* the voltage solves ``(W - C) phi = h`` by stencil conjugate gradients on the GPU.

Two per-pixel outputs are produced: expected visits ``w phi`` and node current
``1/2 sum_u |c_uv (phi_u - phi_v)|``, the analogue of Omniscape's cumulative current.
"""

import csv
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.warp import transform

from .certified import Normalized, refined_solve
from .network import DIRS
from .solvers import StencilOperator, conjugate_gradient
from .walkers import shift_to_target


def load_state(state_dir: Path, theta: float = 1.0
               ) -> tuple[np.ndarray, np.ndarray, rasterio.Affine, object]:
    """Return permeability (raised to ``theta``), habitat, the raster transform and CRS.

    Larger ``theta`` penalises poor permeability more and moves the summed-path model toward
    EcoScape's best-path model (note, Proposition ``prop:theta-limit``).
    """
    with (state_dir / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    with rasterio.open(state_dir / "terrain.tif") as src:
        terrain = src.read(1)
        affine, crs = src.transform, src.crs
    with rasterio.open(state_dir / "habitat.tif") as src:
        habitat = src.read(1).astype(float)
    lut = np.zeros(max(int(terrain.max()), max(table)) + 1)
    for code, value in table.items():
        lut[code] = value
    p = lut[terrain] ** theta
    p[habitat > 0] = 1.0
    return p, habitat, affine, crs


def node_current(op: StencilOperator, phi: torch.Tensor) -> torch.Tensor:
    """Return ``1/2 sum_u |c_uv (phi_u - phi_v)|`` at every pixel."""
    total = torch.zeros_like(phi)
    for k, (dr, dc) in enumerate(DIRS):
        total += (op.c[k] * (phi - shift_to_target(phi, -dr, -dc))).abs()
    return 0.5 * total


def solve_state(state_dir: Path, d: float, device: str = "mps", rtol: float = 1e-5,
                theta: float = 1.0
                ) -> tuple[dict[str, np.ndarray], np.ndarray, int, object, object]:
    """Solve one state; return per-pixel outputs, habitat, CG iterations, transform and CRS."""
    p, habitat, affine, crs = load_state(state_dir, theta)
    dtype = torch.float32 if device == "mps" else torch.float64
    q = 1.5 / d**2
    op = StencilOperator(p, q, device=device, dtype=dtype)
    phi_np, iterations = conjugate_gradient(op, habitat, rtol=rtol)
    phi = torch.as_tensor(phi_np, device=op.device, dtype=dtype)
    outputs = {"visits": (op.w * phi).cpu().numpy(), "current": node_current(op, phi).cpu().numpy()}
    return outputs, habitat, iterations, affine, crs


def solve_state_certified(state_dir: Path, d: float, eps: float = 1e-5, theta: float = 1.0
                          ) -> tuple[dict[str, np.ndarray], np.ndarray, float, int, object, object]:
    """Like ``solve_state``, with a mixed-precision solve and a float64 error certificate.

    Returns the outputs, habitat, the certified relative error of the normalized solution,
    the float32 sweeps used, the transform and the CRS.
    """
    p, habitat, affine, crs = load_state(state_dir, theta)
    q = 1.5 / d**2
    low_device = "mps" if torch.backends.mps.is_available() else "cpu"
    op_low = Normalized(p, low_device, torch.float32)
    op_high = Normalized(p, "cpu", torch.float64)
    sol = refined_solve(op_low, op_high, habitat, q, eps)
    phi_np = op_high.phi(sol.x)
    op = StencilOperator(p, q, device="cpu", dtype=torch.float64)
    phi = torch.as_tensor(phi_np, dtype=torch.float64)
    outputs = {"visits": (op.w * phi).numpy(), "current": node_current(op, phi).numpy()}
    return outputs, habitat, sol.certified_rel_error, sol.sweeps, affine, crs


def cell_averages(rows: list[dict[str, str]], outputs: dict[str, np.ndarray],
                  habitat: np.ndarray, affine: rasterio.Affine,
                  crs: object) -> dict[str, dict[str, float]]:
    """Average each output over the 3 x 3 pixels under each cell, and over their habitat."""
    xs, ys = transform("EPSG:4326", crs, [float(r["lng"]) for r in rows],
                       [float(r["lat"]) for r in rows])
    inv = ~affine
    result: dict[str, dict[str, float]] = {}
    for r, x, y in zip(rows, xs, ys):
        col, row = inv * (x, y)
        i, j = int(np.floor(row)), int(np.floor(col))
        if i < 1 or j < 1 or i + 2 > habitat.shape[0] or j + 2 > habitat.shape[1]:
            continue
        hwin = habitat[i - 1 : i + 2, j - 1 : j + 2] > 0
        values: dict[str, float] = {}
        for name, a in outputs.items():
            win = a[i - 1 : i + 2, j - 1 : j + 2]
            values[name] = float(win.mean())
            values[name + "_in_hab"] = float(win[hwin].mean()) if hwin.any() else 0.0
        result[r["Square"]] = values
    return result


def half_cauchy_nodes(median: float, truncation: float, nodes: int = 8) -> np.ndarray:
    """Equal-probability quadrature nodes of EcoScape's truncated half-Cauchy law.

    EcoScape draws the number of rounds from a half-Cauchy law truncated to
    ``[0.5, truncation + 0.5]`` whose truncated median is ``median``
    (``ecoscape_connectivity.half_cauchy``; the published runs use ``truncation = 4 d``).
    Returns the medians of ``nodes`` bins of equal probability.
    """
    a, b = 0.5, truncation + 0.5

    def cdf(x: float, sigma: float) -> float:
        return 2.0 / np.pi * np.arctan(x / sigma)

    lo, hi = 1e-6, 1e6
    for _ in range(200):
        sigma = np.sqrt(lo * hi)
        mid = 0.5 * (cdf(a, sigma) + cdf(b, sigma))
        # F(median) below the midpoint means the truncated median exceeds ``median``.
        if cdf(median, sigma) < mid:
            hi = sigma
        else:
            lo = sigma
    fa, fb = cdf(a, sigma), cdf(b, sigma)
    u = fa + (np.arange(nodes) + 0.5) / nodes * (fb - fa)
    return sigma * np.tan(np.pi * u / 2.0)


def solve_state_mixture(state_dir: Path, d: float, theta: float = 1.0, nodes: int = 8,
                        eps: float = 1e-4, q_max: float = 0.5
                        ) -> tuple[dict[str, np.ndarray], np.ndarray, int, object, object]:
    """Killed-network outputs averaged over EcoScape's half-Cauchy dispersal law.

    The walk's root-mean-square distance ``D`` follows the truncated half-Cauchy law with
    median ``d`` and truncation ``4 d``; each node uses ``q = min(1.5 / D^2, q_max)``. All
    nodes come from one multi-shift Krylov run (Lean: ``krylov_shift``).
    """
    from .certified import multishift_cg

    p, habitat, affine, crs = load_state(state_dir, theta)
    dists = half_cauchy_nodes(d, 4.0 * d, nodes)
    qs = [min(1.5 / float(x) ** 2, q_max) for x in dists]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "mps" else torch.float64
    op = Normalized(p, device, dtype)
    solves, sweeps = multishift_cg(op, op.rhs(habitat), qs, eps=eps)
    visits = np.zeros(p.shape)
    current = np.zeros(p.shape)
    for q, sol in zip(qs, solves):
        phi_np = op.phi(sol.x).astype(np.float64)
        stencil = StencilOperator(p, q, device="cpu", dtype=torch.float64)
        phi = torch.as_tensor(phi_np, dtype=torch.float64)
        visits += (stencil.w * phi).numpy() / nodes
        current += node_current(stencil, phi).numpy() / nodes
    return {"visits": visits, "current": current}, habitat, sweeps, affine, crs
