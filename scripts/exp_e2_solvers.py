"""Experiment E2: random walkers against a deterministic solver, at equal accuracy.

For each landscape size and dispersal scale, compute the exact current (sparse direct solve)
and compare, by wall-clock time and relative error of the net flux over all edges:

* stencil conjugate gradients (Jacobi preconditioned) at several tolerances;
* residual splitting with several numbers of walkers per unit source (one replicate);
* independent walkers at one walker count, for reference.

Both methods use the same 8-neighbour stencil primitive, so the comparison is on equal terms
per sweep. The question is where, if anywhere, randomness wins for pure current.

Usage: ``uv run python exp_e2_solvers.py --sizes 128,256 --ds 8,16``
"""

import argparse
import time

import numpy as np
import torch

from ecoqs.network import Exact, net_flux, solve_exact, step_probabilities, synthetic_landscape
from ecoqs.solvers import StencilOperator, conjugate_gradient
from ecoqs.walkers import Simulator


def rel_error(flux: np.ndarray, exact: np.ndarray) -> float:
    """Relative l1 error of a net-flux field."""
    return float(np.abs(flux - exact).sum() / np.abs(exact).sum())


def cg_flux(p: np.ndarray, q: float, phi: np.ndarray) -> np.ndarray:
    """Net flux implied by a voltage field."""
    crossings = step_probabilities(p, q) * (p * phi)[None, :, :]
    return net_flux(crossings)


def main() -> None:
    """Run the benchmark and print a table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="128,256")
    parser.add_argument("--ds", default="8,16")
    parser.add_argument("--walkers", default="1,4,16,64")
    parser.add_argument("--tols", default="1e-2,1e-3,1e-4,1e-6")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dtype = torch.float32 if args.device == "mps" else torch.float64
    print("size\td\tmethod\tparam\ttime_s\tsweeps\trel_err")
    for size in [int(a) for a in args.sizes.split(",")]:
        for d in [float(a) for a in args.ds.split(",")]:
            q = 1.0 / d**2
            p, h = synthetic_landscape(size, size, args.seed)
            exact: Exact = solve_exact(p, q, h)
            target = exact.net_flux()
            op = StencilOperator(p, q, device=args.device, dtype=dtype)
            for tol in [float(a) for a in args.tols.split(",")]:
                start = time.perf_counter()
                phi, iterations = conjugate_gradient(op, h, rtol=tol)
                elapsed = time.perf_counter() - start
                err = rel_error(cg_flux(p, q, phi), target)
                print(f"{size}\t{d:g}\tCG\t{tol:g}\t{elapsed:.3f}\t{iterations}\t{err:.2e}")
            sim = Simulator(p, q, device=args.device, dtype=dtype)
            for walkers in [int(a) for a in args.walkers.split(",")]:
                start = time.perf_counter()
                res = sim.run(h, walkers, 1, "residual", rng="hash", seed=args.seed)
                elapsed = time.perf_counter() - start
                err = rel_error(net_flux(res.crossings)[0], target)
                print(f"{size}\t{d:g}\tresidual\t{walkers}\t{elapsed:.3f}\t{res.steps}\t{err:.2e}")
            walkers = 16
            start = time.perf_counter()
            res = sim.run(h, walkers, 1, "independent", seed=args.seed)
            elapsed = time.perf_counter() - start
            err = rel_error(net_flux(res.crossings)[0], target)
            print(f"{size}\t{d:g}\tindependent\t{walkers}\t{elapsed:.3f}\t{res.steps}\t{err:.2e}")


if __name__ == "__main__":
    main()
