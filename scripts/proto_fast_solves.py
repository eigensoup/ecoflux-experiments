"""Prototype: accuracy of fast approximations to the killed-network solve, at deterministic cost.

The killed network solves ``A phi = s`` with ``A = diag(p) - C`` on the 8-neighbour grid,
``C_uv = (1 - q)/8 p_u p_v``. Write ``A = K + L`` with ``L`` the graph Laplacian of the
conductances ``C`` and ``K = diag(p_u - sum_v C_uv) >= q p`` the killing. Every approximation keeps
``K`` exactly and replaces ``L`` by the Laplacian of a sparser graph ``H``:

* ``cg-k``: Jacobi-preconditioned CG stopped after k iterations (the baseline: any shortcut must beat
  stopping early at equal cost);
* ``axial``: drop the diagonal edges, axial weights x3 (matches the per-axis diffusivity);
* ``sample-f``: keep each edge with probability f, weight 1/f (unbiased Laplacian);
* ``tree-*``: a spanning tree (or forest) with weights scaled by ``alpha`` = total conductance of G
  over that of the tree, solved exactly in linear time (leaf elimination, then back-substitution).
  Sequential steps = 2 x depth. ``bfs``: minimum-depth tree from the centre (optimal depth);
  ``forest-h``: multi-root BFS forest with depth <= h; ``maxw``: maximum-conductance spanning tree
  (optimal by weight, unbounded depth);
* ``coarse<f>+k``: solve on f x f blocks at d / f, prolong (scaled), then k fine CG iterations;
* ``tpcg-*-k``: CG preconditioned by that tree solve, k iterations (k = 0 is the tree solve itself;
  k -> infinity is exact).

Accuracy: visits ``v = p phi`` against the exact solve (CG to 1e-10), on habitat pixels: relative L2
error and Spearman correlation. Cost: flops per pixel (approximate) and sequential steps. No wall
clock is measured.

Usage: ``proto_fast_solves.py <state dir> <d> [crop px=768]``. Appends to results_fast_solves.tsv.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.stats import spearmanr

from ecoqs.arm_b import load_state
from ecoqs.out import out_path

HALF = [(0, 1), (1, -1), (1, 0), (1, 1)]  # each undirected 8-neighbour edge once
FLOPS_CG8, FLOPS_CG4, FLOPS_TREE = 30, 22, 9  # per pixel: CG iteration (8- / 4-neighbour), tree solve


def edges(p: np.ndarray, q: float, dirs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected edges (u, v, conductance) between active pixels."""
    h, w = p.shape
    idx = np.arange(h * w).reshape(h, w)
    us, vs, cs = [], [], []
    for dr, dc in dirs:
        a = idx[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
        b = idx[max(0, dr):h - max(0, -dr) or None, max(0, dc):w - max(0, -dc) or None]
        a, b = a.ravel(), b.ravel()
        c = (1 - q) / 8 * p.ravel()[a] * p.ravel()[b]
        keep = c > 0
        us.append(a[keep]); vs.append(b[keep]); cs.append(c[keep])
    return np.concatenate(us), np.concatenate(vs), np.concatenate(cs)


def laplacian(n: int, u, v, c) -> sp.csr_matrix:
    W = sp.coo_matrix((np.r_[c, c], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    return sp.diags(np.asarray(W.sum(1)).ravel()) - W


def pcg(A, b, apply_minv, iters=None, rtol=1e-10, checkpoints=(), x0=None):
    """Preconditioned CG; returns final x and {k: x_k} at the checkpoints."""
    x = np.zeros_like(b) if x0 is None else x0.copy(); r = b - A @ x; z = apply_minv(r); d = z.copy(); rz = r @ z
    snaps, k, bn = {}, 0, np.linalg.norm(b)
    if 0 in checkpoints:
        snaps[0] = x.copy()
    while (iters is None or k < iters) and np.linalg.norm(r) > rtol * bn:
        ad = A @ d; al = rz / (d @ ad); x += al * d; r -= al * ad
        z = apply_minv(r); rzn = r @ z; d = z + rzn / rz * d; rz = rzn; k += 1
        if k in checkpoints:
            snaps[k] = x.copy()
    return x, snaps, k


class TreeSolver:
    """Exact solve of (K + alpha L_T) x = b on a forest, by levels (depth = sequential steps)."""

    def __init__(self, n, kdiag, parent, wpar, order, depth):
        self.parent, self.w, self.depth = parent, wpar, depth
        srt = order[np.argsort(depth[order], kind="stable")]
        self.levels = np.split(srt, np.cumsum(np.bincount(depth[order]))[:-1])
        deg = np.zeros(n)
        nz = parent >= 0
        np.add.at(deg, np.flatnonzero(nz), wpar[nz]); np.add.at(deg, parent[nz], wpar[nz])
        dg = kdiag + deg
        for lv in reversed(self.levels[1:]):  # eliminate leaves upward; pivots do not depend on b
            np.add.at(dg, parent[lv], -wpar[lv] ** 2 / dg[lv])
        self.piv = np.where(dg > 0, dg, 1.0)  # isolated inactive pixels

    def solve(self, b):
        b = b.copy(); par, w, piv = self.parent, self.w, self.piv
        for lv in reversed(self.levels[1:]):
            np.add.at(b, par[lv], w[lv] * b[lv] / piv[lv])
        x = np.zeros_like(b)
        x[self.levels[0]] = b[self.levels[0]] / piv[self.levels[0]]
        for lv in self.levels[1:]:
            x[lv] = (b[lv] + w[lv] * x[par[lv]]) / piv[lv]
        return x


def tree_from(n, u, v, c, kind, shape, h=None, rng=None):
    """parent, edge weight to parent, BFS order, depth of a spanning forest of G."""
    G = sp.coo_matrix((np.r_[c, c], (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    if kind == "maxw":  # maximum conductance = minimum of 1/c (jitter breaks the ties inside habitat)
        jit = 1 + 1e-6 * rng.random(len(c))
        T = minimum_spanning_tree(sp.coo_matrix((1 / (c * jit), (u, v)), shape=(n, n)).tocsr()).tocoo()
        G = sp.csr_matrix((1 / T.data, (T.row, T.col)), shape=(n, n))
        G = (G + G.T).tocsr()
        roots = None
    elif kind == "bfs":
        roots = None
    else:  # forest with roots on a lattice of spacing 2h: every pixel within h steps of a root
        hh, ww = shape
        rr, cc = np.meshgrid(np.arange(h, hh, 2 * h), np.arange(h, ww, 2 * h), indexing="ij")
        roots = (rr * ww + cc).ravel()
    deg = np.diff(G.indptr)
    # a super-root n joins every component (one root per component, or the lattice roots)
    _, lab = connected_components(G, directed=False)
    if roots is None:
        if kind == "bfs":
            hh, ww = shape
            centre = (hh // 2) * ww + ww // 2
            first = {}
            # the component root is its pixel nearest the centre
            order_d = np.argsort(np.abs(np.arange(n) // ww - hh // 2) + np.abs(np.arange(n) % ww - ww // 2))
            for i in order_d:
                first.setdefault(lab[i], i)
            roots = np.array(list(first.values()))
        else:
            _, idx = np.unique(lab, return_index=True)
            roots = idx
    else:
        _, idx = np.unique(lab, return_index=True)
        roots = np.unique(np.r_[roots[deg[roots] > 0], idx])
    S = sp.bmat([[G, sp.csr_matrix((np.ones(len(roots)), (roots, np.zeros(len(roots), int))), shape=(n, 1))],
                 [sp.csr_matrix((np.ones(len(roots)), (np.zeros(len(roots), int), roots)), shape=(1, n)), None]]).tocsr()
    order, pred = breadth_first_order(S, n, directed=False, return_predecessors=True)
    order = order[1:]
    parent = pred[:n].copy()
    parent[parent == n] = -1
    depth = np.zeros(n, int)
    for i in order:  # BFS order: parents come first
        if parent[i] >= 0:
            depth[i] = depth[parent[i]] + 1
    wpar = np.zeros(n)
    nz = parent >= 0
    wpar[nz] = np.asarray(G[np.flatnonzero(nz), parent[nz]]).ravel()
    return parent, wpar, order, depth


def main() -> None:
    sd, d = Path(sys.argv[1]), float(sys.argv[2])
    crop = int(sys.argv[3]) if len(sys.argv) > 3 else 768
    rng = np.random.default_rng(0)
    p, habitat, *_ = load_state(sd, 1.0)
    H, W = p.shape
    r0, c0 = (H - crop) // 2, (W - crop) // 2
    p = p[r0:r0 + crop, c0:c0 + crop].astype(float)
    hab = habitat[r0:r0 + crop, c0:c0 + crop] > 0
    q, n = 1.5 / d ** 2, crop * crop
    u, v, c = edges(p, q, HALF)
    L = laplacian(n, u, v, c)
    kdiag = p.ravel() - np.asarray(L.diagonal())
    A = (sp.diags(kdiag) + L).tocsr()
    act = p.ravel() > 0
    s = hab.ravel().astype(float)
    jac = np.where(act, 1 / np.maximum(A.diagonal(), 1e-300), 0)
    Aa = A[act][:, act]; sa = s[act]; ja = jac[act]
    na = int(act.sum())

    exact, _, k_exact = pcg(Aa, sa, lambda r: ja * r, rtol=1e-10)
    m = hab.ravel()[act]
    pv = p.ravel()[act]
    ref = (pv * exact)[m]
    sub = slice(None, None, max(1, m.sum() // 100_000))
    rows = []

    def score(name, x, flops, steps, note=""):
        est = (pv * x)[m]
        rel = np.linalg.norm(est - ref) / np.linalg.norm(ref)
        rho = spearmanr(est[sub], ref[sub])[0]
        rows.append((name, rel, rho, flops, steps, note))
        print(f"  {name:18s} relL2 {rel:8.4f}  rho {rho:7.4f}  flops/px {flops:7.0f}  seq steps {steps:6d}  {note}",
              flush=True)

    print(f"{sd.parent.name} {sd.name} crop {crop}^2, d {d:g}, habitat {hab.mean():.2f}, "
          f"exact CG {k_exact} iterations", flush=True)
    ks = (5, 10, 20, 40, 80, 160)
    _, snaps, _ = pcg(Aa, sa, lambda r: ja * r, iters=max(ks), rtol=0, checkpoints=ks)
    for k in ks:
        score(f"cg-{k}", snaps[k], FLOPS_CG8 * k, 3 * k)  # ~3 global reductions per iteration

    _, _, k_prod = pcg(Aa, sa, lambda r: ja * r, rtol=1e-5)
    score("cg-prod", pcg(Aa, sa, lambda r: ja * r, rtol=1e-5)[0], FLOPS_CG8 * k_prod, 3 * k_prod,
          f"production rtol 1e-5, {k_prod} it")

    def system(pp, qq):
        uu, vv, cc = edges(pp, qq, HALF)
        LL = laplacian(pp.size, uu, vv, cc)
        AA = (sp.diags(pp.ravel() - np.asarray(LL.diagonal())) + LL).tocsr()
        aa = pp.ravel() > 0
        return AA[aa][:, aa], aa

    for f in (2, 4):  # coarse solve on f x f blocks at d / f, prolonged, then k fine CG iterations
        g = crop // f
        pc = p.reshape(g, f, g, f).mean((1, 3)); scs = hab.reshape(g, f, g, f).mean((1, 3))
        Ac, ac = system(pc, 1.5 / (d / f) ** 2)
        jc = 1 / Ac.diagonal()
        xc, _, kc = pcg(Ac, scs.ravel()[ac], lambda r: jc * r, rtol=1e-5)
        full = np.zeros(g * g); full[ac] = xc
        x0 = np.kron(full.reshape(g, g), np.ones((f, f))).ravel()[act]
        x0 *= (x0 @ sa) / (x0 @ (Aa @ x0))  # best scale in the A-norm
        coarse_cost = FLOPS_CG8 * kc / f ** 2
        kk = (0, 5, 10, 20, 40)
        _, snaps, _ = pcg(Aa, sa, lambda r: ja * r, iters=max(kk), rtol=0, checkpoints=kk, x0=x0)
        for k in kk:
            score(f"coarse{f}+{k}", snaps[k], coarse_cost + FLOPS_CG8 * k, 3 * (kc + k), f"coarse {kc} it")

    def solve_with(Lh, name, cost, note=""):
        Ah = (sp.diags(kdiag) + Lh).tocsr()[act][:, act]
        dj = 1 / np.maximum(Ah.diagonal(), 1e-300)
        x, _, k = pcg(Ah, sa, lambda r: dj * r, rtol=1e-6)
        score(name, x, cost * k, 3 * k, note + f"{k} it")

    ax = (np.abs(u - v) == 1) | (np.abs(u - v) == crop)
    solve_with(3 * laplacian(n, u[ax], v[ax], c[ax]), "axial x3", FLOPS_CG4, "4-nbr, ")
    for f in (0.5, 0.25):
        keep = rng.random(len(c)) < f
        solve_with(laplacian(n, u[keep], v[keep], c[keep] / f), f"sample-{f:g}", 13 + 34 * f,
                   f"{keep.mean():.2f} of edges, ")

    tot = c.sum()
    for kind, h in (("bfs", None), ("forest", 64), ("forest", 16), ("maxw", None)):
        name = kind if h is None else f"forest-{h}"
        parent, wpar, order, depth = tree_from(n, u, v, c, kind, (crop, crop), h, rng)
        alpha = tot / wpar.sum()
        for a_ in (1.0, alpha):
            ts = TreeSolver(n, kdiag, parent, a_ * wpar, order, depth)
            x = ts.solve(s)[act]
            score(f"tree-{name}" + ("" if a_ == 1 else "-a"), x, FLOPS_TREE, 2 * int(depth.max()),
                  f"alpha {a_:.2f}, depth {depth.max()}")
        ts = TreeSolver(n, kdiag, parent, alpha * wpar, order, depth)
        full = np.zeros(n)

        def tree_minv(r):
            full[act] = r
            return ts.solve(full)[act]
        kk = (1, 2, 5, 10, 20)
        _, snaps, _ = pcg(Aa, sa, tree_minv, iters=max(kk), rtol=0, checkpoints=kk)
        for k in kk:
            score(f"tpcg-{name}-{k}", snaps[k], (FLOPS_CG8 + FLOPS_TREE) * k, (3 + 2 * int(depth.max())) * k)

    table = out_path("results_fast_solves.tsv")
    if not table.exists():
        table.write_text("tile\tcrop\td\tmethod\trel_l2\tspearman\tflops_per_px\tseq_steps\tnote\n")
    with table.open("a") as fh:
        for r in rows:
            fh.write(f"{sd.parent.name}/{sd.name}\t{crop}\t{d:g}\t{r[0]}\t{r[1]:.5f}\t{r[2]:.5f}\t{r[3]:.0f}\t{r[4]}\t{r[5]}\n")


if __name__ == "__main__":
    main()
