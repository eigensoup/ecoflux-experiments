"""Rank of the per-target edge-current functionals for Omniscape's hard windows.

Usage: ``uv run python exp_window_rank.py``. Output: results_window_rank.txt.

The Lean theorem ``WindowRank.softCC_card_le`` proves, for the soft-window version (each target
grounded inside the killed network), that the functionals ``h ↦ i^{(o)}(x → y)`` are linearly
independent across targets ``o``. Then any exact algorithm for the cumulative current at ``x`` must
take at least ``T`` linear measurements of ``h``. This script checks the same independence for the
hard windows of Definition ``def:cc``, where each target has its own disc and operator.

For a target ``o``, the window is the component of ``o`` in the disc of radius ``r`` (pixels with
``p > 0``), with conductances ``p_u p_v / 8`` and ground at ``o``. The current on ``x → y`` from a
unit source at ``z`` is ``c_xy (e_x - e_y)ᵀ L_o⁻¹ e_z``, so the whole functional is one solve,
``c_xy L_o⁻¹ (e_x - e_y)``. Stack these over targets and compute singular values.

Reported per case:
* ``T``: targets whose window contains the edge ``x → y`` (``o ∉ {x, y}``);
* ``rank``: numerical rank at relative tolerance ``1e-9`` (``= T`` means independent);
* ``r6``, ``r3``: number of singular values above ``1e-6`` and ``1e-3`` of the largest, the
  number of measurements that suffice to reproduce the functionals to that relative accuracy;
* ``smin``: ``σ_T / σ_1``.
Columns are restricted either to all pixels (sources anywhere, as in the Lean theorem) or to
habitat pixels only (sources where Omniscape puts them).
"""

import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ecoqs.out import out_path
from ecoqs.network import DIRS, neighbour_values, synthetic_landscape

EIGHT = np.ones((3, 3), dtype=bool)
OUT = out_path("results_window_rank.txt")


def laplacian(p: np.ndarray, comp: np.ndarray, kill: float | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
    """Weighted Laplacian on the pixels ``comp`` with conductances ``p_u p_v / 8``.

    With ``kill = q`` it is instead ``L + K`` of the killed network: conductances
    ``(1 - q) p_u p_v / 8`` and ground conductance ``p_u - sum_v c_uv``.
    """
    n = int(comp.sum())
    index = -np.ones(comp.shape, dtype=np.int64)
    index[comp] = np.arange(n)
    pc = np.where(comp, p, 0.0)
    scale = 1.0 if kill is None else 1.0 - kill
    rows, cols, vals = [], [], []
    diag = np.zeros(comp.shape)
    for dr, dc in DIRS:
        pv = neighbour_values(pc, dr, dc)
        iv = neighbour_values(index.astype(float) + 1.0, dr, dc).astype(np.int64) - 1
        edge = comp & (pv > 0)
        cond = scale * pc[edge] * pv[edge] / 8.0
        rows.append(index[edge])
        cols.append(iv[edge])
        vals.append(-cond)
        diag[edge] += cond
    if kill is not None:
        diag = np.where(comp, pc, 0.0)  # diag(C 1) + K = W = diag(p)
    rows.append(index[comp])
    cols.append(index[comp])
    vals.append(diag[comp])
    lap = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(n, n))
    return lap, index


def hard_functional(p: np.ndarray, o: tuple[int, int], x: tuple[int, int], y: tuple[int, int],
                    r: int) -> np.ndarray | None:
    """``z ↦`` current on ``x → y`` per unit source at ``z``, in the hard window of target ``o``.

    Returns ``None`` when the window's component does not contain both ``x`` and ``y``.
    """
    if o in (x, y):
        return None
    rr, cc = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    disc = (rr - o[0]) ** 2 + (cc - o[1]) ** 2 <= r * r
    labels, _ = ndi.label(disc & (p > 0), structure=EIGHT)
    comp = labels == labels[o]
    if not (comp[x] and comp[y]):
        return None
    lap, index = laplacian(p, comp)
    g = index[o]
    keep = np.arange(lap.shape[0]) != g
    rhs = np.zeros(lap.shape[0])
    rhs[index[x]] += 1.0
    rhs[index[y]] -= 1.0
    w = np.zeros(lap.shape[0])
    w[keep] = spla.spsolve(lap[keep][:, keep].tocsc(), rhs[keep])
    out = np.zeros(p.shape)
    out[comp] = w[index[comp]]
    return p[x] * p[y] / 8.0 * out.ravel()


def soft_functionals(p: np.ndarray, targets: list[tuple[int, int]], x: tuple[int, int],
                     y: tuple[int, int], q: float) -> np.ndarray:
    """Rows ``c (G_x - G_y - β_o G_o)`` of the Lean theorem, ``G = (L + K)⁻¹`` (dense)."""
    comp = p > 0
    a, index = laplacian(p, comp, kill=q)
    G = np.linalg.inv(a.toarray())
    ix, iy = index[x], index[y]
    rows = []
    for o in targets:
        if o in (x, y):
            continue
        io = index[o]
        beta = (G[ix, io] - G[iy, io]) / G[io, io]
        f = np.zeros(p.size)
        f[np.flatnonzero(comp.ravel())] = (1 - q) * p[x] * p[y] / 8.0 * (G[ix] - G[iy] - beta * G[io])
        rows.append(f)
    return np.array(rows)


def rank_stats(F: np.ndarray) -> dict:
    s = np.linalg.svd(F, compute_uv=False)
    T = F.shape[0]
    return {
        "T": T,
        "rank": int((s > 1e-9 * s[0]).sum()),
        "r6": int((s > 1e-6 * s[0]).sum()),
        "r3": int((s > 1e-3 * s[0]).sum()),
        "smin": float(s[T - 1] / s[0]) if len(s) >= T else 0.0,
    }


def hard_case(p: np.ndarray, h: np.ndarray, x: tuple[int, int], y: tuple[int, int], r: int) -> dict:
    targets = [tuple(t) for t in np.argwhere(h > 0)
               if (t[0] - x[0]) ** 2 + (t[1] - x[1]) ** 2 <= (r + 1) ** 2]
    rows = [f for o in targets if (f := hard_functional(p, o, x, y, r)) is not None]
    if not rows:
        empty = {"T": 0, "rank": 0, "r6": 0, "r3": 0, "smin": float("nan")}
        return {"all": empty, "hab": empty}
    F = np.array(rows)
    hab = (h > 0).ravel()
    return {"all": rank_stats(F), "hab": rank_stats(F[:, hab])}


def private_check(p: np.ndarray, h: np.ndarray, x: tuple[int, int], y: tuple[int, int], r: int,
                  hab_only: bool) -> tuple[int, int, int]:
    """Check the hypothesis of ``WindowRank.hardCC_card_le``.

    Targets are the habitat pixels whose window contains ``x → y``, ordered by (column, row).
    Returns ``(T, east, crescent)``: the number of targets, the number whose functional is nonzero
    at the pixel ``r`` steps east (the corollary ``hardCC_card_le_east``), and the number whose
    functional is nonzero somewhere outside the discs of all earlier targets (the theorem).
    With ``hab_only`` the private pixel must also be habitat.
    """
    n0, n1 = p.shape
    near = [tuple(t) for t in np.argwhere(h > 0)
            if (t[0] - x[0]) ** 2 + (t[1] - x[1]) ** 2 <= (r + 1) ** 2]
    funcs = {}
    for o in near:
        f = hard_functional(p, o, x, y, r)
        if f is not None:
            funcs[o] = f.reshape(p.shape)
    targets = sorted(funcs, key=lambda o: (o[1], o[0]))
    rr, cc = np.mgrid[0:n0, 0:n1]
    outside = np.ones(p.shape, dtype=bool)  # outside every earlier disc
    east = cres = 0
    for o in targets:
        F = funcs[o]
        tol = 1e-12 * np.abs(F).max()
        e = (o[0], o[1] + r)
        if e[1] < n1 and abs(F[e]) > tol and (not hab_only or h[e] > 0):
            east += 1
        mask = outside & ((h > 0) if hab_only else True)
        if (np.abs(F[mask]) > tol).any():
            cres += 1
        outside &= (rr - o[0]) ** 2 + (cc - o[1]) ** 2 > r * r
    return len(targets), east, cres


def pick_pixel(p: np.ndarray, h: np.ndarray, r: int) -> tuple[int, int]:
    """A matrix pixel (0 < p < 1) with a passable right neighbour, at least ``2r`` from the
    border, with the most habitat within ``r``."""
    n0, n1 = p.shape
    best, arg = -1, None
    for i in range(2 * r, n0 - 2 * r):
        for j in range(2 * r, n1 - 2 * r - 1):
            if not (0 < p[i, j] < 1 and p[i, j + 1] > 0):
                continue
            cnt = h[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1].sum()
            if cnt > best:
                best, arg = cnt, (i, j)
    return arg


def fmt(name: str, res: dict) -> str:
    a, b = res["all"], res["hab"]
    return (f"{name:<34} T={a['T']:>5}  all: rank={a['rank']:>5} r6={a['r6']:>5} r3={a['r3']:>5} "
            f"smin={a['smin']:.1e}   hab: rank={b['rank']:>5} r6={b['r6']:>5} r3={b['r3']:>5} "
            f"smin={b['smin']:.1e}")


def main() -> None:
    lines = []
    t0 = time.time()

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    emit("Hard windows (Definition def:cc), edge x -> x + (0, 1) at the grid centre.")
    rng = np.random.default_rng(0)
    for r in (4, 8, 12, 16):
        n = 4 * r + 7
        x = (n // 2, n // 2)
        y = (x[0], x[1] + 1)
        p = np.ones((n, n))
        emit(fmt(f"open p=1, h=1, r={r}", hard_case(p, np.ones((n, n)), x, y, r)))
        h = (rng.random((n, n)) < 0.3).astype(float)
        emit(fmt(f"open p=1, h~Bern(0.3), r={r}", hard_case(p, h, x, y, r)))
    for seed in (1, 2, 3):
        for r in (8, 12):
            n = 6 * r + 7
            p, h = synthetic_landscape(n, n, seed)
            x = pick_pixel(p, h, r)
            y = (x[0], x[1] + 1)
            emit(fmt(f"synthetic seed={seed}, r={r}, x={x}", hard_case(p, h, x, y, r)))

    emit("")
    emit("Private-pixel hypothesis of hardCC_card_le: targets ordered by (column, row).")
    emit("Counts: T, nonzero at the east pixel (corollary), nonzero outside earlier discs (theorem).")
    rng = np.random.default_rng(0)
    cases = []
    for r in (4, 8, 12):
        n = 4 * r + 7
        x = (n // 2, n // 2)
        cases.append((f"open p=1, h=1, r={r}", np.ones((n, n)), np.ones((n, n)), x, r))
        cases.append((f"open p=1, h~Bern(0.3), r={r}", np.ones((n, n)),
                      (rng.random((n, n)) < 0.3).astype(float), x, r))
    for seed in (1, 2, 3):
        r = 8
        n = 6 * r + 7
        p, h = synthetic_landscape(n, n, seed)
        cases.append((f"synthetic seed={seed}, r={r}", p, h, pick_pixel(p, h, r), r))
    for name, p, h, x, r in cases:
        y = (x[0], x[1] + 1)
        a = private_check(p, h, x, y, r, False)
        b = private_check(p, h, x, y, r, True)
        emit(f"{name:<34} sources anywhere: T={a[0]:>4} east={a[1]:>4} crescent={a[2]:>4}   "
             f"habitat only: east={b[1]:>4} crescent={b[2]:>4}")

    emit("")
    emit("Soft windows (the Lean theorem's setting), all pixels as targets, q = 1.5 / l^2.")
    for ell, n in ((4, 25), (8, 41)):
        p, _ = synthetic_landscape(n, n, 7)
        x = (n // 2, n // 2)
        y = (x[0], x[1] + 1)
        p[x] = max(p[x], 0.5)
        p[y] = max(p[y], 0.5)
        for rad in (ell, 2 * ell, None):
            targets = [tuple(t) for t in np.argwhere(p > 0)
                       if rad is None or (t[0] - x[0]) ** 2 + (t[1] - x[1]) ** 2 <= rad**2]
            st = rank_stats(soft_functionals(p, targets, x, y, 1.5 / ell**2))
            label = f"soft, l={ell}, {n}x{n}, targets " + ("all" if rad is None else f"<= {rad}")
            emit(f"{label:<34} T={st['T']:>5}  rank={st['rank']:>5} r6={st['r6']:>5} "
                 f"r3={st['r3']:>5} smin={st['smin']:.1e}")

    emit(f"\nTotal time {time.time() - t0:.0f} s.")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
