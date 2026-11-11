"""Restoration planning with exact gains: checks of Proposition ``prop:restoration``.

1. The set-gain formula against brute-force re-solves.
2. Supermodularity: the mixed difference f(S+u+v) - f(S+u) - f(S+v) + f(S) over random
   triples, and its decay with the distance between u and v.
3. A gap-crossing example where greedy restoration by exact single-pixel gains is beaten by
   the optimal set of the same size.
4. Crops of a published raster: greedy, static top-k (singleton ranking) and the exhaustive
   optimum over the strongest candidates.

Usage: ``uv run python -u exp_restoration.py [<US-Conform root>]``
"""

import sys
from pathlib import Path

import numpy as np

from ecoqs.network import synthetic_landscape
from ecoqs.restoration import best_subset, greedy, set_gain, visit_operator


def setup(p: np.ndarray, h: np.ndarray, q: float):
    m, index = visit_operator(p, q)
    active = p > 0
    s = h[active].astype(float)
    mu = 1.0 / p[active]
    g = np.linalg.inv(m)
    return m, g, s, mu, index


def check_formula(rng) -> None:
    p, h = synthetic_landscape(24, 24, seed=3)
    q = 1.5 / 6.0**2
    m, g, s, mu, _ = setup(p, h, q)
    psi = g @ s
    cand = np.flatnonzero(mu > 1.0 + 1e-9)
    worst = 0.0
    for size in range(1, 6):
        for _ in range(20):
            sub = list(rng.choice(cand, size, replace=False))
            m2 = m.copy()
            m2[sub, sub] = 1.0
            brute = s @ np.linalg.solve(m2, s) - s @ psi
            worst = max(worst, abs(set_gain(g, psi, psi, mu, sub) - brute) / (s @ psi))
    print(f"[1] set-gain formula vs brute force, |S| = 1..5, 100 sets: max error / J {worst:.1e}")


def check_supermodular(rng) -> None:
    p, h = synthetic_landscape(30, 30, seed=5)
    q = 1.5 / 6.0**2
    _, g, s, mu, index = setup(p, h, q)
    psi = g @ s
    cand = np.flatnonzero(mu > 1.0 + 1e-9)
    coords = np.argwhere(index >= 0)
    f = lambda sub: set_gain(g, psi, psi, mu, sub)
    total = s @ psi
    worst, rows, skipped = np.inf, [], 0
    for _ in range(3000):
        k = int(rng.integers(0, 6))
        pick = list(rng.choice(cand, k + 2, replace=False))
        u, v, base = pick[0], pick[1], pick[2:]
        mixed = f(base + [u, v]) - f(base + [u]) - f(base + [v]) + f(base)
        scale = f(base + [u, v]) - f(base)
        if scale < 1e-12 * total:  # u and v both cut off from habitat
            skipped += 1
            continue
        worst = min(worst, mixed / total)
        dist = int(np.abs(coords[u] - coords[v]).max())
        rows.append((dist, mixed / scale))
    rows = np.array(rows)
    print(f"[2] supermodularity, 3000 random (S, u, v), |S| <= 5: min mixed difference / J "
          f"{worst:+.1e} (negative would be a violation); {skipped} triples with zero pair gain skipped")
    for lo, hi in [(1, 1), (2, 3), (4, 7), (8, 15), (16, 29)]:
        sel = (rows[:, 0] >= lo) & (rows[:, 0] <= hi)
        if sel.any():
            print(f"    distance {lo:2d}-{hi:2d}: median relative interaction {np.median(rows[sel, 1]):.2e}"
                  f"  ({int(sel.sum())} triples)")


def gap_landscape(gap: int, barrier: float, decoy: float):
    """Two habitat blocks separated by a poor band; isolated mediocre decoy pixels outside."""
    hgt, wid = 15, 22 + gap
    p = np.full((hgt, wid), 0.6)
    h = np.zeros((hgt, wid))
    h[3:12, 2:10] = 1.0
    h[3:12, 10 + gap : 18 + gap] = 1.0
    p[:, 10 : 10 + gap] = barrier
    p[h > 0] = 1.0
    decoys = [(2, 3), (2, 7), (12, 3), (12, 7), (2, 12 + gap), (12, 12 + gap)]
    for r, c in decoys:
        p[r, c] = decoy
    return p, h, decoys


def gap_example() -> None:
    """Search a small family for the largest greedy shortfall; candidates are a 3-wide crossing."""
    q = 1.5 / 12.0**2
    worst, settings = None, 0
    for gap in (2, 3):
        for barrier in (0.1, 0.2, 0.3):
            for decoy in (0.01, 0.03, 0.1):
                settings += 1
                p, h, decoys = gap_landscape(gap, barrier, decoy)
                _, g, s, mu, index = setup(p, h, q)
                cross = [int(index[r, c]) for r in range(6, 9) for c in range(10, 10 + gap)]
                dec = [int(index[r, c]) for r, c in decoys]
                budget = len(cross)
                _, gval = greedy(g, s, mu, cross + dec, budget)
                osel, oval = best_subset(g, s, mu, cross + dec, budget)
                gsel, _ = greedy(g, s, mu, cross + dec, budget)
                ratio = gval / oval
                if worst is None or ratio < worst[0]:
                    tag = lambda sel: "".join("c" if u in cross else "d" for u in sel)
                    worst = (ratio, gap, barrier, decoy, budget, gval, oval, tag(gsel), tag(osel))
    ratio, gap, barrier, decoy, budget, gval, oval, gt, ot = worst
    print(f"[3] gap example (worst of {settings} settings): gap {gap}, barrier p {barrier}, decoy p {decoy}, "
          f"budget {budget}")
    print(f"    greedy {gval:.3f} picks '{gt}', optimum {oval:.3f} picks '{ot}' "
          f"(c = crossing, d = decoy); greedy / optimum {ratio:.3f}")


def raster_crops(root: Path, rng) -> None:
    from ecoqs.arm_b import load_state

    state = root / "pilwoo" / "US-NC"
    if not state.exists():
        print("[4] skipped: no raster")
        return
    p_full, h_full, _, _ = load_state(state, 1.0)
    d, size, budget, ncand = 10.5, 40, 4, 22
    q = 1.5 / d**2
    found, ratios, static_ratios = 0, [], []
    for _ in range(400):
        r = int(rng.integers(0, p_full.shape[0] - size))
        c = int(rng.integers(0, p_full.shape[1] - size))
        p, h = p_full[r : r + size, c : c + size], h_full[r : r + size, c : c + size]
        frac = (h > 0).mean()
        if not (0.05 < frac < 0.5) or (p > 0).sum() < 0.8 * size * size:
            continue
        _, g, s, mu, _ = setup(p, h, q)
        psi = g @ s
        pool = np.flatnonzero(mu > 1.0 + 1e-9)
        alpha = mu[pool] - 1.0
        single = alpha * psi[pool] ** 2 / (1.0 - alpha * g[pool, pool])
        cand = [int(u) for u in pool[np.argsort(-single)[:ncand]]]
        _, gval = greedy(g, s, mu, cand, budget)
        _, oval = best_subset(g, s, mu, cand, budget)
        sval = set_gain(g, psi, psi, mu, cand[:budget])
        ratios.append(gval / oval)
        static_ratios.append(sval / oval)
        found += 1
        if found == 12:
            break
    ratios, static_ratios = np.array(ratios), np.array(static_ratios)
    print(f"[4] pilwoo/US-NC, {found} crops {size}x{size}, d={d}, budget {budget}, "
          f"exhaustive over the top {ncand} single-pixel candidates")
    print(f"    greedy / optimum: min {ratios.min():.4f}, median {np.median(ratios):.4f}; "
          f"optimal in {int((ratios > 1 - 1e-9).sum())}/{found}")
    print(f"    static top-{budget} / optimum: min {static_ratios.min():.4f}, "
          f"median {np.median(static_ratios):.4f}")


def main() -> None:
    rng = np.random.default_rng(0)
    check_formula(rng)
    check_supermodular(rng)
    gap_example()
    if len(sys.argv) > 1:
        raster_crops(Path(sys.argv[1]).expanduser(), rng)


if __name__ == "__main__":
    main()
