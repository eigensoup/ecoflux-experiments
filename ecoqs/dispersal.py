"""Distinct visitors and step-weighted visits on small rasters: exact solves and the draft's sweeps.

Two walks on a raster, both killed random walks on a grounded network ``M = L + K``:

* ``ecoflux``: eight neighbours; the walker picks a direction uniformly and enters pixel ``w`` with
  probability ``p_w``, and stops with probability ``q`` per step (``Q(u, w) = (1 - q) p_w / 8``).
* ``steering`` (the draft "Dispersal by random walk: two approaches", 26 Nov 2026): four
  neighbours, conductance ``2 / (R_u + R_w)``, death conductance ``g``; the walker moves to ``w``
  with probability ``C_uw / (g + D_u)``.

Exact quantities (sparse LU, for rasters up to a few hundred pixels on a side):

* visits ``psi = diag(M) phi`` with ``phi = M^-1 h``;
* self-visits ``N(v, v) = M_vv G_vv``;
* distinct visitors ``S(v) = phi_v / G_vv - h_v`` and, excluding a set ``A`` of sources,
  ``S_ext(v) = (G (h - h 1_A))_v / G_vv``.

The draft's approximations, implemented as written there:

* Approach 1: ``N_self`` from exact early returns (lattice probing, ``m`` sweeps) plus extrapolated
  late returns ``alpha_p E1(m / d^2) + beta_p d^2``;
* Approach 2: ``S2 = sum_{k=1}^T w_k a_k`` for step weights ``w_k``.

Power-law weights as mixtures of killed walks (notes, Section "Variants"):
``(k + 1)^-beta e^{-k/T} = E[(1 - q)^k]`` with ``q = 1 - exp(-(t + 1/T))`` and ``t ~ Gamma(beta, 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage, special

KING = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
ROOK = [(-1, 0), (0, -1), (0, 1), (1, 0)]


@dataclass
class Network:
    """A grounded network on the pixels of a raster where ``keep`` is true."""

    M: sp.csc_matrix
    """Grounded Laplacian ``L + K`` on the kept pixels."""
    Q: sp.csr_matrix
    """Substochastic transition matrix ``diag(M)^-1 C``."""
    keep: np.ndarray
    """Boolean mask, shape ``(H, W)``."""
    index: np.ndarray
    """Pixel -> row of ``M``, ``-1`` off the network."""

    @property
    def diag(self) -> np.ndarray:
        return self.M.diagonal()

    def vec(self, a: np.ndarray) -> np.ndarray:
        """Raster -> vector on the kept pixels."""
        return a[self.keep].astype(float)

    def raster(self, x: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """Vector on the kept pixels -> raster."""
        out = np.full(self.keep.shape, fill)
        out[self.keep] = x
        return out


def _edges(keep: np.ndarray, dirs: list[tuple[int, int]]):
    """Index arrays ``(u, w, du, dw)`` of directed edges between kept pixels."""
    H, W = keep.shape
    idx = np.full(keep.shape, -1)
    idx[keep] = np.arange(keep.sum())
    us, ws, pos_u, pos_w = [], [], [], []
    for dr, dc in dirs:
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        a = idx[r0:r1, c0:c1]
        b = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        m = (a >= 0) & (b >= 0)
        us.append(a[m])
        ws.append(b[m])
        rr, cc = np.nonzero(m)
        pos_u.append((rr + r0, cc + c0))
        pos_w.append((rr + r0 + dr, cc + c0 + dc))
    return idx, np.concatenate(us), np.concatenate(ws), pos_u, pos_w


def ecoflux_network(p: np.ndarray, q: float) -> Network:
    """The ecoflux killed network for permeability ``p`` and stopping probability ``q``."""
    keep = p > 0
    idx, u, w, _, _ = _edges(keep, KING)
    pv = p[keep].astype(float)
    n = len(pv)
    alpha = (1.0 - q) / 8.0
    c = alpha * pv[u] * pv[w]
    C = sp.csr_matrix((c, (u, w)), shape=(n, n))
    k = pv - np.asarray(C.sum(axis=1)).ravel()
    M = (sp.diags(np.asarray(C.sum(axis=1)).ravel() + k) - C).tocsc()
    Q = sp.diags(1.0 / pv) @ C
    return Network(M, Q.tocsr(), keep, idx)


def steering_network(R: np.ndarray, g: float) -> Network:
    """The draft's four-neighbour network: conductance ``2/(R_u + R_w)``, death conductance ``g``."""
    keep = np.isfinite(R) & (R > 0)
    idx, u, w, _, _ = _edges(keep, ROOK)
    Rv = R[keep].astype(float)
    n = len(Rv)
    c = 2.0 / (Rv[u] + Rv[w])
    C = sp.csr_matrix((c, (u, w)), shape=(n, n))
    D = np.asarray(C.sum(axis=1)).ravel()
    M = (sp.diags(D + g) - C).tocsc()
    Q = sp.diags(1.0 / (D + g)) @ C
    return Network(M, Q.tocsr(), keep, idx)


@dataclass
class Exact:
    """Exact visits, self-visits and distinct visitors at selected pixels."""

    psi: np.ndarray
    """Visits on the whole network (vector)."""
    phi: np.ndarray
    """Voltage on the whole network (vector)."""
    targets: np.ndarray
    """Rows of the selected pixels."""
    Gvv: np.ndarray
    """``G_vv`` at the targets."""

    def nself(self, net: Network) -> np.ndarray:
        return net.diag[self.targets] * self.Gvv

    def distinct(self, h: np.ndarray) -> np.ndarray:
        """``S(v) = phi_v / G_vv - h_v`` at the targets (``h`` a vector)."""
        return self.phi[self.targets] / self.Gvv - h[self.targets]


def exact(net: Network, h: np.ndarray, targets: np.ndarray, lu=None) -> tuple[Exact, object]:
    """Exact solve for source vector ``h`` and ``G_vv`` at ``targets``; returns the LU for reuse."""
    lu = lu or spla.splu(net.M)
    phi = lu.solve(h)
    E = np.zeros((net.M.shape[0], len(targets)))
    E[targets, np.arange(len(targets))] = 1.0
    G = lu.solve(E)
    Gvv = G[targets, np.arange(len(targets))]
    return Exact(net.diag * phi, phi, np.asarray(targets), Gvv), lu


def excluded(lu, h: np.ndarray, A: np.ndarray, targets: np.ndarray, Gvv: np.ndarray) -> np.ndarray:
    """``S_ext(v)``: distinct visitors from sources outside the boolean vector ``A``."""
    hx = np.where(A, 0.0, h)
    return lu.solve(hx)[targets] / Gvv


def sweeps(net: Network, a0: np.ndarray, steps: int, weights: dict[str, np.ndarray] | None = None,
           tol: float = 0.0) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    """Run ``a_{k+1} = Q^T a_k``. Returns the total ``sum_{k>=0} a_k`` (stopping early once the
    living mass falls below ``tol`` times the initial mass), the weighted sums
    ``sum_{k=1}^{len(w)} w_k a_k`` for each weight sequence, and the number of sweeps done."""
    QT = net.Q.T.tocsr()
    a = a0.astype(float).copy()
    total = a.copy()
    out = {name: np.zeros_like(a) for name in (weights or {})}
    m0 = a.sum()
    k = 0
    for k in range(1, steps + 1):
        a = QT @ a
        total += a
        for name, w in (weights or {}).items():
            if k <= len(w):
                out[name] += w[k - 1] * a
        if tol and a.sum() < tol * m0 and all(k >= len(w) for w in (weights or {}).values()):
            break
    return total, out, k


def early_returns(net: Network, m: int, batch: int = 64) -> np.ndarray:
    """Draft Approach 1, lattice probing: ``u_k(v)`` for ``k = 0..m`` at every pixel, exactly.

    One unit on each pixel of a lattice of spacing ``m + 1`` (in rows and columns), ``m`` sweeps; a
    walker needs more than ``m`` steps to reach another lattice pixel, so the value at a lattice
    pixel after ``k`` sweeps is its own return probability. Valid for four- and eight-neighbour
    walks, since both need ``m + 1`` steps to move ``m + 1`` pixels in a row or column."""
    H, W = net.keep.shape
    n = net.M.shape[0]
    QT = net.Q.T.tocsr()
    s = m + 1
    u = np.zeros((m + 1, n))
    offsets = [(i, j) for i in range(s) for j in range(s)]
    for b0 in range(0, len(offsets), batch):
        cols = []
        for (i, j) in offsets[b0:b0 + batch]:
            lat = np.zeros((H, W), bool)
            lat[i::s, j::s] = True
            cols.append(net.vec(lat & net.keep) > 0)
        X = np.array(cols, float).T  # (n, batch)
        mask = X > 0
        for k in range(m + 1):
            if k:
                X = QT @ X
            u[k] += (X * mask).sum(axis=1)
    return u


def draft_nself(u: np.ndarray, d: float, patch_area: np.ndarray, fit: int = 5) -> np.ndarray:
    """Draft Approach 1: ``N_self = sum_{k<=m} u_k + alpha E1(m/d^2) + beta d^2``, with ``alpha``
    the average of ``k u_k`` over the last ``fit`` steps and ``beta = 1/A`` (0 off habitat)."""
    m = u.shape[0] - 1
    ks = np.arange(m - fit + 1, m + 1)
    alpha = (ks[:, None] * u[ks]).mean(axis=0)
    beta = np.where(patch_area > 0, 1.0 / np.maximum(patch_area, 1), 0.0)
    return u.sum(axis=0) + alpha * special.exp1(m / d**2) + beta * d**2


def patch_areas(habitat: np.ndarray) -> np.ndarray:
    """Area of the four-connected habitat patch containing each pixel (0 off habitat)."""
    lab, _ = ndimage.label(habitat)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return sizes[lab]


def gamma_mixture(beta: float, T: float, J: int, rule: str = "log") -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``q_j`` and weights ``omega_j`` with ``sum_j omega_j (1 - q_j)^k ~ (k+1)^-beta e^{-k/T}``,
    from ``t ~ Gamma(beta, 1)`` and ``q = 1 - exp(-(t + 1/T))``.

    ``rule="log"``: trapezoid rule in ``s = log t`` on ``[log(a), log(60)]`` with ``a = 1e-3 / T``, plus a
    node at ``t = 0`` carrying the mass of ``(0, a)``; this resolves the small ``t`` (long walks)
    that the power-law tail needs. ``rule="laguerre"``: generalised
    Gauss-Laguerre, accurate for small ``k`` only (kept for comparison)."""
    if rule == "laguerre":
        t, w = special.roots_genlaguerre(J, beta - 1.0)
        w = w / special.gamma(beta)
    else:
        a = 1e-3 / T
        s = np.linspace(np.log(a), np.log(60.0), J - 1)
        hs = s[1] - s[0]
        t = np.exp(s)
        w = hs * t**beta * np.exp(-t) / special.gamma(beta)
        w[[0, -1]] *= 0.5
        # The mass of t in (0, a), placed at t = 0: walks killed only by the cutoff 1/T.
        t = np.concatenate([[0.0], t])
        w = np.concatenate([[special.gammainc(beta, a)], w])
    return 1.0 - np.exp(-(t + 1.0 / T)), w
