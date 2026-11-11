"""Experiment E1: unbiasedness and variance of the split schemes against the exact solve.

On a synthetic landscape, run each split scheme with many independent replicates and compare:

* the mean net flux on every edge, and the mean visits, with the exact current and visits
  (bias z-scores; should look standard normal);
* the variance per edge and pixel with that of independent walkers (ratios; the theorems
  predict ratio at most 1 for ``residual``, up to sampling noise, but not for
  ``systematic``).

Usage: ``uv run python exp_e1_variance.py --size 32 --d 6 --walkers 20 --replicates 400``
"""

import argparse
import time

import numpy as np
import torch

from ecoqs.network import net_flux, solve_exact, synthetic_landscape
from ecoqs.walkers import Simulator


def summarize(name: str, est: np.ndarray, exact: np.ndarray, ref_var: np.ndarray | None,
              mask: np.ndarray) -> tuple[str, np.ndarray]:
    """Return a summary line of bias and variance statistics, and the per-item variance."""
    replicates = est.shape[0]
    mean = est.mean(0)
    var = est.var(0, ddof=1)
    se = np.sqrt(var / replicates)
    ok = mask & (se > 0)
    z = (mean[ok] - exact[ok]) / se[ok]
    line = (f"{name:28s} max|z|={np.abs(z).max():5.2f}  frac|z|>3={np.mean(np.abs(z) > 3):.4f}"
            f"  rel.bias={np.abs(mean[ok] - exact[ok]).sum() / np.abs(exact[ok]).sum():.2e}")
    if ref_var is not None:
        both = ok & (ref_var > 0)
        ratio = var[both] / ref_var[both]
        line += (f"  var ratio: pooled={var[both].sum() / ref_var[both].sum():.3f}"
                 f" median={np.median(ratio):.3f} p95={np.quantile(ratio, 0.95):.3f}"
                 f" max={ratio.max():.3f}")
    return line, var


def main() -> None:
    """Run the experiment and print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--d", type=float, default=6.0)
    parser.add_argument("--walkers", type=int, default=20)
    parser.add_argument("--replicates", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strong", type=float, default=0.05,
                        help="keep edges and pixels above this fraction of the maximum")
    args = parser.parse_args()

    dtype = torch.float32 if args.device == "mps" else torch.float64
    q = 1.0 / args.d**2
    p, h = synthetic_landscape(args.size, args.size, args.seed)
    exact = solve_exact(p, q, h)
    exact_flux = exact.net_flux()
    # Only well-visited edges and pixels: rare events give very noisy variance estimates.
    flux_mask = np.abs(exact_flux) > args.strong * np.abs(exact_flux).max()
    visit_mask = exact.visits > args.strong * exact.visits.max()
    sim = Simulator(p, q, device=args.device, dtype=dtype)

    print(f"# E1: size={args.size} d={args.d} q={q:.4f} walkers/unit={args.walkers} "
          f"replicates={args.replicates} habitat px={int(h.sum())} edges={int(flux_mask.sum())}")
    runs = [("independent", "torch"), ("residual", "torch"), ("residual", "hash"),
            ("systematic", "torch"), ("systematic", "hash")]
    ref_flux_var: np.ndarray | None = None
    ref_visit_var: np.ndarray | None = None
    for scheme, rng in runs:
        start = time.perf_counter()
        res = sim.run(h, args.walkers, args.replicates, scheme, rng=rng, seed=args.seed + 7)
        elapsed = time.perf_counter() - start
        flux = net_flux(res.crossings)
        print(f"\n[{scheme}/{rng}] steps={res.steps} uniforms/px/step={res.uniforms_per_step_pixel:.0f}"
              f" time={elapsed:.1f}s")
        line, fvar = summarize("  net flux", flux, exact_flux, ref_flux_var, flux_mask)
        print(line)
        line, vvar = summarize("  visits", res.visits, exact.visits, ref_visit_var, visit_mask)
        print(line)
        if scheme == "independent":
            ref_flux_var, ref_visit_var = fvar, vvar


if __name__ == "__main__":
    main()
