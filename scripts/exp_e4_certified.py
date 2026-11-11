"""Experiment E4: certified solvers on a published state raster.

On one species and state (default Pileated Woodpecker, North Carolina):

1. Certified CG at the published dispersal distance: iterations, certified bound, true error
   against a tight float64 reference, and the guaranteed sweep count from ``krylov_approx``.
2. Multi-shift CG for dispersal scales 0.5x, 1x and 2x in one run, against three separate
   certified solves: sweeps, time, and certified bounds.
3. Certified tiling: split the map into tiles, solve each tile plus a border of
   ``certified_border`` pixels with only the sources inside it, and compare the tile
   interiors with the full-map solution.

Usage: ``uv run python exp_e4_certified.py <US-Conform root> [species] [state]``
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from ecoqs.arm_b import load_state
from ecoqs.certified import (Normalized, certified_border, certified_cg, certified_sweeps,
                             multishift_cg, refined_solve)

DISPERSAL = {"acowoo": 45.0, "pilwoo": 42.0, "stejay": 22.0}


def main() -> None:
    """Run the three parts and print a report."""
    root = Path(sys.argv[1]).expanduser()
    species = sys.argv[2] if len(sys.argv) > 2 else "pilwoo"
    state = sys.argv[3] if len(sys.argv) > 3 else "US-NC"
    p, h, _, _ = load_state(root / species / state)
    d = DISPERSAL[species]
    q = 1.5 / d**2
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    eps = 1e-4
    print(f"# {species} {state} shape={p.shape} d={d:g} q={q:.2e} device={device} eps={eps:g}")

    # Reference: float64 on CPU, tight tolerance.
    ref_op = Normalized(p, "cpu", torch.float64)
    start = time.perf_counter()
    ref = certified_cg(ref_op, ref_op.rhs(h), q, eps=1e-10)
    x_ref = ref.x.numpy()
    print(f"reference: {ref.iterations} iterations, certified {ref.certified_rel_error:.1e}, "
          f"{time.perf_counter() - start:.1f}s (cpu float64)")

    # 1. Certified CG on the GPU.
    op = Normalized(p, device, torch.float32)
    b = op.rhs(h)
    certified_cg(op, b, q, eps=eps)  # Warm-up.
    start = time.perf_counter()
    sol = certified_cg(op, b, q, eps=eps)
    elapsed = time.perf_counter() - start
    err = np.linalg.norm(sol.x.cpu().numpy() - x_ref) / np.linalg.norm(x_ref)
    print(f"\n[1] certified CG: {sol.iterations} sweeps (guarantee {certified_sweeps(q, eps)}), "
          f"{elapsed:.2f}s, certified rel. error {sol.certified_rel_error:.2e}, "
          f"true {err:.2e}")

    # 1b. Mixed precision with a float64 certificate.
    for scale in (1.0, 2.0):
        qk = 1.5 / (d * scale) ** 2
        start = time.perf_counter()
        ref_k = ref if scale == 1.0 else certified_cg(ref_op, ref_op.rhs(h), qk, eps=1e-10)
        t_ref = time.perf_counter() - start
        start = time.perf_counter()
        rs = refined_solve(op, ref_op, h, qk, eps=eps)
        elapsed = time.perf_counter() - start
        err = float(torch.linalg.vector_norm(rs.x - ref_k.x) / torch.linalg.vector_norm(ref_k.x))
        print(f"[1b] refined, scale {scale}: {rs.steps} refinement steps, {rs.sweeps} float32 sweeps, "
              f"{elapsed:.2f}s, certified {rs.certified_rel_error:.2e}, true {err:.2e} "
              f"(float64-only CG: {ref_k.iterations} sweeps to 1e-10)")

    # 2. Multi-shift CG over three dispersal scales.
    qs = [1.5 / (d * s) ** 2 for s in (0.5, 1.0, 2.0)]
    start = time.perf_counter()
    solves, sweeps = multishift_cg(op, b, qs, eps=eps)
    t_multi = time.perf_counter() - start
    start = time.perf_counter()
    separate = [certified_cg(op, b, qk, eps=eps) for qk in qs]
    t_sep = time.perf_counter() - start
    print(f"\n[2] multi-shift: {sweeps} sweeps, {t_multi:.2f}s for 3 scales; "
          f"separate: {sum(s.iterations for s in separate)} sweeps, {t_sep:.2f}s")
    for scale, qk, ms, sp in zip((0.5, 1.0, 2.0), qs, solves, separate):
        diff = float(torch.linalg.vector_norm(ms.x - sp.x) / torch.linalg.vector_norm(sp.x))
        print(f"    scale {scale}: certified {ms.certified_rel_error:.2e} "
              f"(separate {sp.certified_rel_error:.2e}), multi vs separate {diff:.1e}")

    # 3. Certified tiling.
    tile = 400
    border = certified_border(q, eps)
    height, width = p.shape
    x_tiled = np.zeros_like(x_ref)
    start = time.perf_counter()
    tiles = 0
    for r0 in range(0, height, tile):
        for c0 in range(0, width, tile):
            r1, c1 = min(r0 + tile, height), min(c0 + tile, width)
            if h[r0:r1, c0:c1].sum() == 0 and p[r0:r1, c0:c1].max() == 0:
                continue
            R0, C0 = max(0, r0 - border), max(0, c0 - border)
            R1, C1 = min(height, r1 + border), min(width, c1 + border)
            sub = Normalized(p[R0:R1, C0:C1], device, torch.float32)
            s = certified_cg(sub, sub.rhs(h[R0:R1, C0:C1]), q, eps=eps / 10)
            x_tiled[r0:r1, c0:c1] = s.x.cpu().numpy()[r0 - R0 : r1 - R0, c0 - C0 : c1 - C0]
            tiles += 1
    t_tiles = time.perf_counter() - start
    err_tiled = np.linalg.norm(x_tiled - x_ref) / np.linalg.norm(x_ref)
    max_err = np.abs(x_tiled - x_ref).max() / np.abs(x_ref).max()
    print(f"\n[3] tiling: {tiles} tiles of {tile}px with certified border {border}px "
          f"({border / d:.1f} d), {t_tiles:.1f}s sequential; rel. error {err_tiled:.2e}, "
          f"max pixel error / max {max_err:.2e}")


if __name__ == "__main__":
    main()
