"""Sampled windowed cumulative current against the exact Omniscape-style computation.

Usage: ``uv run python exp_omniscape.py [<US-Conform root>]``. Output: results_omniscape.txt.

For each landscape: solve every habitat window exactly (the reference ``CC``), then compare
estimators that solve only a fraction of the windows:

* Poisson HT, uniform inclusion probability;
* Poisson HT, inclusion probability proportional to the number of sources in the window;
* systematic lattice of stride k with a random offset (unbiased);
* block: the same lattice with a fixed offset (biased, like Omniscape's block size);
* the killed current ``I_q`` (one global solve), with the best scalar ``mu`` fitted to ``CC``.

Errors are relative L1, ``sum |est - CC| / sum CC``, averaged over replicates.
"""

import sys
import time
from pathlib import Path

import numpy as np

from ecoqs.out import out_path
from ecoqs.network import synthetic_landscape
from ecoqs.omniscape import (killed_current, lattice, poisson, size_weighted_pi, target_maps,
                             window_current)

REPS = 20


def rel(est: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(est - ref).sum() / ref.sum())


def conservation_check(p: np.ndarray, h: np.ndarray, r: int, t: tuple[int, int]) -> float:
    """Total node current of one window equals ... nothing simple; check instead that the
    ground absorbs all sources: the current into ``t`` equals the number of sources."""
    from ecoqs.network import DIRS, neighbour_values
    import scipy.ndimage as ndi

    flat, node, nsrc = window_current(p, h, t, r)
    # At the ground every edge carries current inward, so I_t(t) = 1/2 * (number of sources).
    width = p.shape[1]
    at_t = node[flat == t[0] * width + t[1]]
    return float(abs(2.0 * at_t[0] - nsrc)) if nsrc > 0 else 0.0


def run(name: str, p: np.ndarray, h: np.ndarray, r: int, out) -> None:
    rng = np.random.default_rng(1)
    print(f"\n# {name}: shape {p.shape}, r = {r}, habitat targets {int(((h > 0) & (p > 0)).sum())}",
          file=out, flush=True)
    t0 = time.time()
    maps = target_maps(p, h, r)
    t_all = time.time() - t0
    n = len(maps.targets)
    cc = maps.total()
    worst = max(conservation_check(p, h, r, tuple(maps.targets[j])) for j in
                rng.choice(n, size=min(20, n), replace=False))
    print(f"exact: {n} window solves in {t_all:.1f}s ({1e3 * t_all / n:.2f} ms each); "
          f"ground-current check max error {worst:.1e}", file=out, flush=True)
    print("method\tfraction\tsolves\trel_L1_mean\trel_L1_sd\trel_bias_of_mean\tcover_2sd",
          file=out, flush=True)
    for k in (8, 4, 2):
        f = 1.0 / (k * k)
        rows = {"poisson-uniform": [], "poisson-size": [], "systematic": []}
        solves = {key: [] for key in rows}
        means = {key: np.zeros_like(cc) for key in rows}
        cover = {"poisson-uniform": [], "poisson-size": []}
        mask = cc > 1e-3 * cc.max()
        for _ in range(REPS):
            for key, pi in (("poisson-uniform", np.full(n, f)),
                            ("poisson-size", size_weighted_pi(maps, f))):
                est, var, s = poisson(maps, pi, rng)
                rows[key].append(rel(est, cc))
                solves[key].append(s)
                means[key] += est / REPS
                cover[key].append(float(np.mean(np.abs(est - cc)[mask] <=
                                                2.0 * np.sqrt(var[mask]) + 1e-12)))
            est, s = lattice(maps, k, (int(rng.integers(k)), int(rng.integers(k))))
            rows["systematic"].append(rel(est, cc))
            solves["systematic"].append(s)
            means["systematic"] += est / REPS
        for key in rows:
            cv = f"{np.mean(cover[key]):.3f}" if key in cover else "-"
            print(f"{key}\t1/{k * k}\t{np.mean(solves[key]):.0f}\t{np.mean(rows[key]):.4f}\t"
                  f"{np.std(rows[key]):.4f}\t{rel(means[key], cc):.4f}\t{cv}", file=out,
                  flush=True)
        est, s = lattice(maps, k, ((k - 1) // 2, (k - 1) // 2))
        print(f"block(fixed)\t1/{k * k}\t{s}\t{rel(est, cc):.4f}\t-\t{rel(est, cc):.4f}\t-",
              file=out, flush=True)
    for lam in (0.5, 1.0, 2.0, 4.0, 8.0):
        iq = killed_current(p, h, lam / r ** 2)
        ratio = cc[iq > 0] / iq[iq > 0]
        wts = iq[iq > 0]
        order = np.argsort(ratio)
        cum = np.cumsum(wts[order])
        mu = ratio[order][np.searchsorted(cum, cum[-1] / 2)]  # minimises sum |cc - mu iq|
        print(f"killed I_q (lambda={lam})\t-\t1\t{rel(mu * iq, cc):.4f}\t-\t-\t-", file=out,
              flush=True)


def main() -> None:
    out_path = out_path("results_omniscape.txt")
    with out_path.open("w") as out:
        p, h = synthetic_landscape(128, 128, seed=0)
        run("synthetic 128x128", p, h, 12, out)
        if len(sys.argv) > 1:
            from ecoqs.arm_b import load_state

            root = Path(sys.argv[1]).expanduser()
            p, h, _, _ = load_state(root / "pilwoo" / "US-NC")
            rows, cols = np.nonzero(h > 0)
            # A 200 x 200 crop around the median habitat pixel.
            r0 = int(np.clip(np.median(rows) - 100, 0, p.shape[0] - 200))
            c0 = int(np.clip(np.median(cols) - 100, 0, p.shape[1] - 200))
            pc, hc = p[r0:r0 + 200, c0:c0 + 200], h[r0:r0 + 200, c0:c0 + 200]
            run(f"pilwoo US-NC crop [{r0}:{r0 + 200}, {c0}:{c0 + 200}]", pc, (hc > 0) * 1.0, 20,
                out)
    print(out_path.read_text())


if __name__ == "__main__":
    main()
