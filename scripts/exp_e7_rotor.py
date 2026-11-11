"""Experiment E7: zero-randomness rotor splitting against residual and independent walkers.

For walker counts ``N`` per unit source, report the relative l1 error of the net flux over
all edges and of the visits, and the worst pixel error of the visits relative to the largest
visit count, against the exact solve. ``rotor`` is deterministic, so one run is its error;
for the random schemes the error is averaged over replicates. ``N * error`` is printed to
show the ``1 / N`` rate. Also printed: the largest deficit ``|D(v, d)|`` seen by the rotor.

Landscapes: the synthetic 64 x 64 map of E2, and a 128 x 128 crop of a published state
raster (optional third argument: path to ``US-Conform``).

Usage: ``uv run python exp_e7_rotor.py [walkers] [replicates] [US-Conform root]``
"""

import sys
import time
from pathlib import Path

import numpy as np

from ecoqs.network import net_flux, solve_exact, synthetic_landscape
from ecoqs.walkers import Simulator


def errors(res, exact, flux_exact) -> np.ndarray:
    """Per replicate: flux l1, visits l1, visits max-pixel (relative)."""
    flux = net_flux(res.crossings)
    l1_f = np.abs(flux - flux_exact).sum(axis=(1, 2, 3)) / np.abs(flux_exact).sum()
    l1_v = np.abs(res.visits - exact.visits).sum(axis=(1, 2)) / exact.visits.sum()
    max_v = np.abs(res.visits - exact.visits).max(axis=(1, 2)) / exact.visits.max()
    return np.stack([l1_f, l1_v, max_v], 1)


def run(name: str, p: np.ndarray, h: np.ndarray, d: float, walkers: list[int],
        replicates: int) -> None:
    """Print one table."""
    q = 1.0 / d**2
    exact = solve_exact(p, q, h)
    flux_exact = exact.net_flux()
    sim = Simulator(p, q)
    print(f"\n## {name}: shape {p.shape}, d={d:g}, habitat px {int(h.sum())}")
    print("N\tscheme\tflux_l1\tvisits_l1\tvisits_max\tN*flux_l1\ttime_s\tmax|D|")
    for n in walkers:
        for scheme in ("independent", "residual", "rotor"):
            reps = 1 if scheme == "rotor" else replicates
            start = time.perf_counter()
            res = sim.run(h, n, reps, scheme, seed=11)
            elapsed = time.perf_counter() - start
            e = errors(res, exact, flux_exact).mean(0)
            deficit = f"{sim.max_deficit:.3f}" if scheme == "rotor" else "-"
            print(f"{n}\t{scheme}\t{e[0]:.2e}\t{e[1]:.2e}\t{e[2]:.2e}\t{n * e[0]:.1f}\t"
                  f"{elapsed / reps:.2f}\t{deficit}")


def main() -> None:
    """Run on the synthetic map and, if given, on a published crop."""
    walkers = [int(a) for a in (sys.argv[1] if len(sys.argv) > 1 else
                                "16,64,256,1024,4096,16384").split(",")]
    replicates = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    p, h = synthetic_landscape(64, 64, 3)
    run("synthetic", p, h, 8.0, walkers, replicates)
    if len(sys.argv) > 3:
        from ecoqs.arm_b import load_state
        p, h, _, _ = load_state(Path(sys.argv[3]).expanduser() / "pilwoo" / "US-NC")
        p, h = p[1024:1152, 1536:1664], h[1024:1152, 1536:1664]
        run("pilwoo US-NC crop [1024:1152, 1536:1664]", p, h, 8.0, walkers, replicates)


if __name__ == "__main__":
    main()
