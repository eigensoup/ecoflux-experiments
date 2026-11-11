"""Experiment E5: certified reduced basis over theta, dispersal distance and class tables.

On a crop of a published state raster (default Pileated Woodpecker, North Carolina):

* Family A (tuning): ``theta`` log-uniform in ``[0.5, 4]`` and ``d`` log-uniform in
  ``[d0 / 2, 2 d0]``; the published table.
* Family B (scenarios): as A, and every class transmission multiplied by
  ``exp(sigma Z)``, ``Z`` standard normal, clipped to at most ``1``.

For each family: greedy basis with the certified estimator on a training set, then on a fresh
test set the true and certified relative errors of the visits ``psi``, online against truth
solve time, and the singular values of the test snapshots (a proxy for the Kolmogorov width).

Usage: ``uv run python exp_e5_reduced.py <US-Conform root> [species] [state] [crop] [tol]``
where ``crop`` is ``r0:r1,c0:c1`` or ``full``.
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import rasterio

from ecoqs.reduced import build_affine, class_mu, greedy, relative_bound, truth_solve

DISPERSAL = {"acowoo": 45.0, "pilwoo": 42.0, "stejay": 22.0}


def load(state_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """Return terrain, habitat and the transmission table."""
    with (state_dir / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    with rasterio.open(state_dir / "terrain.tif") as src:
        terrain = src.read(1)
    with rasterio.open(state_dir / "habitat.tif") as src:
        habitat = src.read(1).astype(float)
    return terrain, habitat, table


def sample(rng: np.random.Generator, net, table: dict[int, float], d0: float, n: int,
           sigma: float) -> list[tuple[np.ndarray, float]]:
    """Draw ``n`` parameter points ``(mu, q)``."""
    out = []
    for _ in range(n):
        theta = float(np.exp(rng.uniform(np.log(0.5), np.log(4.0))))
        d = float(np.exp(rng.uniform(np.log(d0 / 2), np.log(2 * d0))))
        tab = dict(table)
        if sigma > 0:
            for c in net.codes:
                tab[c] = min(1.0, table[c] * float(np.exp(sigma * rng.standard_normal())))
        out.append((class_mu(net, tab, theta), 1.5 / d**2))
    return out


def run_family(name: str, net, train, test, tol: float, max_size: int,
               mu_ref: np.ndarray, q_ref: float) -> None:
    """Greedy on ``train``, report on ``test``."""
    print(f"\n## family {name}: {len(train)} training points, {len(test)} test points")
    start = time.perf_counter()
    rb, _ = greedy(net, train, tol=tol, max_size=max_size, mu_ref=mu_ref, q_ref=q_ref,
                   log=lambda m: print(m) if m.strip().split()[0][2:].isdigit()
                   and int(m.strip().split()[0][2:]) % 10 == 0 else None)
    offline = time.perf_counter() - start
    print(f"offline: N={rb.size}, {offline:.1f}s")
    true_err, cert, eucl, t_online, t_truth, iters, snaps = [], [], [], [], [], [], []
    for mu, q in test:
        start = time.perf_counter()
        coef, bound, approx_norm = rb.solve(mu, q)
        t_online.append(time.perf_counter() - start)
        start = time.perf_counter()
        psi, it = truth_solve(net, mu, q)
        t_truth.append(time.perf_counter() - start)
        iters.append(it)
        snaps.append(psi / np.linalg.norm(psi))
        approx = rb.expand(coef)
        true_err.append(rb.x_norm(psi - approx) / rb.x_norm(psi))
        eucl.append(np.linalg.norm(psi - approx) / np.linalg.norm(psi))
        cert.append(relative_bound(bound, approx_norm))
    true_err, cert, eucl = np.array(true_err), np.array(cert), np.array(eucl)
    print(f"test (X-norm): true rel. error max {true_err.max():.2e} median {np.median(true_err):.2e}; "
          f"certified max {cert.max():.2e} median {np.median(cert):.2e}; "
          f"bound >= true on {np.mean(cert >= true_err):.0%} of points; "
          f"effectivity median {np.median(cert / true_err):.1f}")
    print(f"test (Euclidean, visits): true rel. error max {eucl.max():.2e} "
          f"median {np.median(eucl):.2e}")
    print(f"time: online {1e3 * np.mean(t_online):.2f} ms, truth CG {np.mean(t_truth):.2f} s "
          f"({np.mean(iters):.0f} iterations), speed-up {np.mean(t_truth) / np.mean(t_online):.0f}x")
    sv = np.linalg.svd(np.stack(snaps, axis=1), compute_uv=False)
    sv = sv / sv[0]
    picks = [i for i in (0, 4, 9, 19, 29, 39, 49) if i < sv.size]
    print("test snapshot singular values / first: "
          + ", ".join(f"s{i + 1}={sv[i]:.1e}" for i in picks))


def main() -> None:
    """Run both families."""
    root = Path(sys.argv[1]).expanduser()
    species = sys.argv[2] if len(sys.argv) > 2 else "pilwoo"
    state = sys.argv[3] if len(sys.argv) > 3 else "US-NC"
    crop = sys.argv[4] if len(sys.argv) > 4 else "1024:1536,1536:2048"
    tol = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
    terrain, habitat, table = load(root / species / state)
    if crop != "full":
        (r0, r1), (c0, c1) = [tuple(int(v) for v in part.split(":")) for part in crop.split(",")]
        terrain, habitat = terrain[r0:r1, c0:c1], habitat[r0:r1, c0:c1]
    net = build_affine(terrain, habitat, table)
    d0 = DISPERSAL[species]
    print(f"# {species} {state} crop {crop} shape {terrain.shape}: {net.source.size} active "
          f"pixels, {net.n_classes - 1} land-cover classes + habitat, "
          f"habitat fraction {net.source.mean():.2f}, d0={d0:g}, tol={tol:g}")
    rng = np.random.default_rng(0)
    train_a, test_a = sample(rng, net, table, d0, 200, 0.0), sample(rng, net, table, d0, 40, 0.0)
    train_b, test_b = sample(rng, net, table, d0, 150, 0.5), sample(rng, net, table, d0, 30, 0.5)
    # Two references. "centre": the published table at the geometric centre of the theta and
    # d ranges. "flat": p = 1 everywhere with the smallest q of the range, so that every
    # coefficient ratio is at least (1 - q_max) / (1 - q_min) for every table at once.
    centre = (class_mu(net, table, np.sqrt(0.5 * 4.0)), 1.5 / d0**2)
    flat = (np.ones(net.n_classes), 1.5 / (2 * d0) ** 2)
    run_family("A (theta, d), centre reference", net, train_a, test_a, tol, 80, *centre)
    run_family("A (theta, d), flat reference", net, train_a, test_a, tol, 80, *flat)
    run_family("B (theta, d, tables sigma=0.5), flat reference", net, train_b, test_b, tol,
               100, *flat)


if __name__ == "__main__":
    main()
