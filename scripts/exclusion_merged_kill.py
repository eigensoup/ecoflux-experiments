"""Exact infinite-horizon variances: palindromic exclusion vs independent walkers.

Run: uv run python exclusion_merged_kill.py [trials]. Output: results_merged_kill.txt.
The theorems exclusion_variance_le and exclusion_netflux_variance_le predict ratio <= 1 in
the first three rows; the fourth (net flux, killing merged into a swap substep) exceeds 1.

Phases: list of (matching, pi, s). matching: list of edges (a, b); pi: dict edge -> swap prob;
s: list of survival probabilities per site (applied after the swap, at the destination).
Score: net flux on edge (eu, ev): +1 for a move eu -> ev that survives, -1 for ev -> eu.
Also visits (weights f per site, counted at phase 0) for a sanity check.
"""
import itertools
import random
import sys

import numpy as np


def partner_map(n, matching):
    p = list(range(n))
    for a, b in matching:
        p[a], p[b] = b, a
    return p


def edge_of(matching):
    e = {}
    for k, (a, b) in enumerate(matching):
        e[a] = k
        e[b] = k
    return e


def score_move(w, d, eu, ev, mode, f, phase):
    """Score of one walker moving from w to d (None = dead)."""
    if mode == "flux":
        if w == eu and d == ev:
            return 1.0
        if w == ev and d == eu:
            return -1.0
        return 0.0
    return 0.0


def visit_score(x, f, phase, mode):
    if mode == "visits" and phase == 0:
        return sum(f[i] for i in range(len(x)) if x[i])
    return 0.0


def exclusion(n, phases, x0, eu, ev, mode, f):
    m = len(phases)
    configs = list(itertools.product([0, 1], repeat=n))
    idx = {c: i for i, c in enumerate(configs)}
    N = len(configs)
    size = m * N
    # transitions: list of (prob, score, next_index) per state
    trans = [[] for _ in range(size)]
    for j, (matching, pi, s) in enumerate(phases):
        par = partner_map(n, matching)
        eof = edge_of(matching)
        ne = len(matching)
        for c in configs:
            st = j * N + idx[c]
            if not any(c):
                continue  # no walkers: value and second moment are 0
            vs = visit_score(c, f, j, mode)
            for coins in itertools.product([0, 1], repeat=ne):
                pc = 1.0
                for k in range(ne):
                    pk = pi[k]
                    pc *= pk if coins[k] else 1 - pk
                if pc == 0:
                    continue
                # destination site of the walker at w
                tgt = [par[w] if (w in eof and coins[eof[w]]) else w for w in range(n)]
                occ_sites = [w for w in range(n) if c[w]]
                dest_sites = [tgt[w] for w in occ_sites]
                for bits in itertools.product([0, 1], repeat=len(occ_sites)):
                    pb = 1.0
                    for w, t, b in zip(occ_sites, dest_sites, bits):
                        pb *= s[t] if b else 1 - s[t]
                    if pb == 0:
                        continue
                    new = [0] * n
                    sc = vs
                    for w, t, b in zip(occ_sites, dest_sites, bits):
                        d = t if b else None
                        if b:
                            new[t] = 1
                        sc += score_move(w, d, eu, ev, mode, f, j)
                    nxt = ((j + 1) % m) * N + idx[tuple(new)]
                    trans[st].append((pc * pb, sc, nxt))
    return solve(size, trans, ((0) * N + idx[tuple(x0)]))


def independent_single(n, phases, w0, eu, ev, mode, f):
    m = len(phases)
    # states: (phase, site) and dead (absorbing, score 0)
    size = m * n + 1
    dead = m * n
    trans = [[] for _ in range(size)]
    trans[dead].append((1.0, 0.0, dead))
    for j, (matching, pi, s) in enumerate(phases):
        par = partner_map(n, matching)
        eof = edge_of(matching)
        for w in range(n):
            st = j * n + w
            vs = f[w] if (mode == "visits" and j == 0) else 0.0
            opts = []
            if w in eof:
                pk = pi[eof[w]]
                opts = [(pk, par[w]), (1 - pk, w)]
            else:
                opts = [(1.0, w)]
            for pt, t in opts:
                if pt == 0:
                    continue
                for b in (1, 0):
                    pb = s[t] if b else 1 - s[t]
                    if pb == 0:
                        continue
                    d = t if b else None
                    sc = vs + score_move(w, d, eu, ev, mode, f, j)
                    nxt = ((j + 1) % m) * n + t if b else dead
                    trans[st].append((pt * pb, sc, nxt))
    return [solve(size, trans, w) for w in range(n)]


def solve(size, trans, start):
    P = np.zeros((size, size))
    r1 = np.zeros(size)
    r2 = np.zeros(size)
    for i, ts in enumerate(trans):
        for p, sc, nx in ts:
            P[i, nx] += p
            r1[i] += p * sc
            r2[i] += p * sc * sc
    A = np.eye(size) - P
    # The dead/empty states are absorbing with zero score; regularise them.
    for i in range(size):
        if P[i, i] == 1.0:
            A[i, i] = 1.0
    v = np.linalg.solve(A, r1)
    cross = np.zeros(size)
    for i, ts in enumerate(trans):
        for p, sc, nx in ts:
            cross[i] += p * 2 * sc * v[nx]
    s2 = np.linalg.solve(A, r2 + cross)
    return s2[start] - v[start] ** 2, v[start]


def compare(n, phases, x0, eu, ev, mode, f):
    vx, mx = exclusion(n, phases, x0, eu, ev, mode, f)
    singles = independent_single(n, phases, None, eu, ev, mode, f)
    vi = sum(singles[w][0] for w in range(n) if x0[w])
    mi = sum(singles[w][1] for w in range(n) if x0[w])
    return vx, vi, mx, mi


def path_phases(n, pis, svec, merged):
    """Palindromic sweep E1, E2, E2, E1 on a path; killing merged into the last substep
    (merged=True) or as a separate fifth substep."""
    E1 = [(i, i + 1) for i in range(0, n - 1, 2)]
    E2 = [(i, i + 1) for i in range(1, n - 1, 2)]
    pi1 = [pis[(a, b)] for a, b in E1]
    pi2 = [pis[(a, b)] for a, b in E2]
    one = [1.0] * n
    if merged:
        return [(E1, pi1, one), (E2, pi2, one), (E2, pi2, one), (E1, pi1, svec)]
    return [(E1, pi1, one), (E2, pi2, one), (E2, pi2, one), (E1, pi1, one), ([], [], svec)]


def search(trials, seed, merged, mode):
    rng = random.Random(seed)
    worst = None
    for _ in range(trials):
        n = rng.choice([2, 3, 4])
        pis = {(i, i + 1): rng.uniform(0.05, 0.5) for i in range(n - 1)}
        svec = [rng.uniform(0.0, 0.99) for _ in range(n)]
        x0 = [rng.randint(0, 1) for _ in range(n)]
        if sum(x0) < 2:
            x0 = [1] * n
        eu = rng.randrange(n - 1)
        ev = eu + 1
        f = [rng.uniform(-1, 1) for _ in range(n)]
        ph = path_phases(n, pis, svec, merged)
        vx, vi, mx, mi = compare(n, ph, x0, eu, ev, mode, f)
        assert abs(mx - mi) < 1e-9, (mx, mi)
        ratio = vx / vi if vi > 1e-12 else 0.0
        if worst is None or ratio > worst[0]:
            worst = (ratio, vx, vi, n, pis, svec, x0, (eu, ev))
    return worst


if __name__ == "__main__":
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    print("Random corridors (2-4 pixels), palindromic sweep E1 E2 E2 E1, exact infinite horizon.")
    print("merged = killing in the last swap substep; otherwise a separate substep.")
    for merged in (False, True):
        for mode in ("visits", "flux"):
            w = search(trials, 1, merged, mode)
            print(f"merged={merged!s:5} mode={mode:6}: max Var_excl/Var_ind = {w[0]:.6f}")
    print()
    print("Explicit example (EcoscapeQs/MergedKill.lean): corridor 0-1-2, pi = 1/3 on {0,1},")
    print("1/2 on {1,2}, survival (0, 1, 0), walkers at 0 and 2, net flux across {0,1}.")
    for merged in (True, False):
        ph = path_phases(3, {(0, 1): 1 / 3, (1, 2): 1 / 2}, [0.0, 1.0, 0.0], merged)
        a, b, _, _ = compare(3, ph, [1, 0, 1], 0, 1, "flux", [0, 0, 0])
        print(f"  merged={merged!s:5}: Var_excl = {a:.6f}, Var_ind = {b:.6f}, ratio = {a / b:.6f}")
