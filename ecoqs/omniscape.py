"""Windowed cumulative current (note, Definition ``def:cc``) and sampled estimators of it.

For each habitat pixel ``t``, the window ``B_t`` is the disc of radius ``r`` around ``t``,
restricted to the 8-connected component of ``t`` among pixels with ``p > 0``. Conductances are
``c_uv = p_u p_v / 8`` between 8-neighbours. Unit sources sit on the habitat of the window,
the ground is ``t``, and the node current is ``I_t(v) = 1/2 sum_u |c_uv (phi_u - phi_v)|``.
The cumulative current is ``CC(v) = sum_t I_t(v)``: one linear solve per habitat pixel.

Sampled estimators (each unbiased unless marked otherwise):

* ``poisson``: include each target independently with probability ``pi_t`` and weight it by
  ``1 / pi_t`` (Horvitz-Thompson). The variance is ``sum_t (1 - pi_t) / pi_t * I_t(v)^2``
  and is estimated without bias by ``sum_{t in S} (1 - pi_t) / pi_t^2 * I_t(v)^2``.
* ``systematic``: targets on a lattice of stride ``k`` with a uniformly random offset,
  weighted by ``k^2``. Each target is included with probability ``1 / k^2``.
* ``block`` (biased baseline): the same lattice with a fixed offset, like Omniscape's
  block-size option.
"""

from dataclasses import dataclass

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .network import DIRS, neighbour_values

EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class TargetMaps:
    """Node-current maps ``I_t`` of every habitat target, stored sparsely."""

    shape: tuple[int, int]
    targets: np.ndarray
    """``(n, 2)`` array of target coordinates."""
    flat_index: list[np.ndarray]
    """For each target, the flat pixel indices of its window."""
    values: list[np.ndarray]
    """For each target, ``I_t`` on those pixels."""
    sources: np.ndarray
    """Number of habitat sources in each window, a proxy for the size of ``I_t``."""

    def total(self, weights: np.ndarray | None = None) -> np.ndarray:
        """Return ``sum_t weights_t * I_t`` (all weights ``1`` by default)."""
        out = np.zeros(self.shape[0] * self.shape[1])
        for j, (idx, val) in enumerate(zip(self.flat_index, self.values)):
            w = 1.0 if weights is None else weights[j]
            if w != 0.0:
                np.add.at(out, idx, w * val)
        return out.reshape(self.shape)


def window_current(p: np.ndarray, h: np.ndarray, t: tuple[int, int], r: int
                   ) -> tuple[np.ndarray, np.ndarray, int]:
    """Solve the window of target ``t``; return flat pixel indices, node currents, sources."""
    height, width = p.shape
    tr, tc = t
    r0, r1 = max(0, tr - r), min(height, tr + r + 1)
    c0, c1 = max(0, tc - r), min(width, tc + r + 1)
    sub_p = p[r0:r1, c0:c1]
    sub_h = h[r0:r1, c0:c1]
    rr, cc = np.mgrid[r0:r1, c0:c1]
    disc = (rr - tr) ** 2 + (cc - tc) ** 2 <= r * r
    labels, _ = ndi.label(disc & (sub_p > 0), structure=EIGHT)
    comp = labels == labels[tr - r0, tc - c0]
    n = int(comp.sum())
    index = -np.ones(comp.shape, dtype=np.int64)
    index[comp] = np.arange(n)
    pc = np.where(comp, sub_p, 0.0)
    rows, cols, vals = [], [], []
    diag = np.zeros(comp.shape)
    for dr, dc in DIRS:
        pv = neighbour_values(pc, dr, dc)
        iv = neighbour_values(index.astype(float) + 1.0, dr, dc).astype(np.int64) - 1
        edge = comp & (pv > 0)
        cond = pc[edge] * pv[edge] / 8.0
        rows.append(index[edge])
        cols.append(iv[edge])
        vals.append(-cond)
        diag[edge] += cond
    rows.append(index[comp])
    cols.append(index[comp])
    vals.append(diag[comp])
    lap = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(n, n))
    g = index[tr - r0, tc - c0]
    keep = np.arange(n) != g
    rhs = sub_h[comp][keep]
    phi = np.zeros(n)
    if keep.sum() > 0 and rhs.any():
        phi[keep] = spla.spsolve(lap[keep][:, keep].tocsc(), rhs)
    phimap = np.zeros(comp.shape)
    phimap[comp] = phi
    node = np.zeros(comp.shape)
    for dr, dc in DIRS:
        pv = neighbour_values(pc, dr, dc)
        phv = neighbour_values(phimap, dr, dc)
        node += np.abs(pc * pv / 8.0 * (phimap - phv))
    node = 0.5 * node * comp
    flat = (rr[comp] * width + cc[comp])
    return flat, node[comp], int(sub_h[comp].sum()) - int(h[tr, tc] > 0)


def target_maps(p: np.ndarray, h: np.ndarray, r: int) -> TargetMaps:
    """Solve every habitat window."""
    targets = np.argwhere((h > 0) & (p > 0))
    flats, vals, srcs = [], [], []
    for tr, tc in targets:
        f, v, s = window_current(p, h, (int(tr), int(tc)), r)
        flats.append(f)
        vals.append(v)
        srcs.append(s)
    return TargetMaps(p.shape, targets, flats, vals, np.array(srcs, dtype=float))


def poisson(maps: TargetMaps, pi: np.ndarray, rng: np.random.Generator
            ) -> tuple[np.ndarray, np.ndarray, int]:
    """Horvitz-Thompson estimate with independent inclusion; also its variance estimate."""
    take = rng.random(len(pi)) < pi
    est = maps.total(np.where(take, 1.0 / pi, 0.0))
    var_w = np.where(take, (1.0 - pi) / pi ** 2, 0.0)
    out = np.zeros(maps.shape[0] * maps.shape[1])
    for j in np.flatnonzero(var_w):
        np.add.at(out, maps.flat_index[j], var_w[j] * maps.values[j] ** 2)
    return est, out.reshape(maps.shape), int(take.sum())


def lattice(maps: TargetMaps, k: int, offset: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Targets on the stride-``k`` lattice through ``offset``, weighted by ``k^2``."""
    on = ((maps.targets[:, 0] - offset[0]) % k == 0) & ((maps.targets[:, 1] - offset[1]) % k == 0)
    return maps.total(np.where(on, float(k * k), 0.0)), int(on.sum())


def size_weighted_pi(maps: TargetMaps, budget: float) -> np.ndarray:
    """Inclusion probabilities proportional to the number of sources, with mean ``budget``."""
    w = np.maximum(maps.sources, 1.0)
    pi = np.minimum(1.0, w * budget * len(w) / w.sum())
    for _ in range(20):  # Redistribute the mass removed by the cap at 1.
        free = pi < 1.0
        deficit = budget * len(w) - pi.sum()
        if deficit <= 1e-9 or not free.any():
            break
        pi[free] = np.minimum(1.0, pi[free] + deficit * w[free] / w[free].sum())
    return pi


def killed_current(p: np.ndarray, h: np.ndarray, q: float) -> np.ndarray:
    """``I_q``: the node current of the killed network (one solve, Definition ``def:killed-cc``)."""
    from .network import solve_exact

    ex = solve_exact(p, q, h)
    net = ex.net_flux()  # (4, H, W) on edges (u, u + DIRS[k]), k < 4
    node = np.zeros(p.shape)
    for k in range(4):
        dr, dc = DIRS[k]
        a = np.abs(net[k])
        node += a
        node += neighbour_values(a, -dr, -dc)  # the same edge seen from u + DIRS[k]
    return 0.5 * node
