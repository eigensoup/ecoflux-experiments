"""Certified reduced basis for the killed EcoScape network over species, theta and dispersal.

In visit coordinates ``psi = W phi`` the network equation ``(W - C) phi = s`` becomes

    M(mu, gamma) psi = s,    M = diag(mu) - gamma A,

with ``mu_u = 1 / p_u``, ``gamma = (1 - q) / 8`` and ``A`` the 0/1 adjacency of the
8-neighbour graph on active pixels. ``M`` is symmetric. Permeability is a table over
land-cover classes, ``p_u = t_{k(u)}^theta`` off habitat and ``p_u = 1`` on habitat, so

    M = sum_k mu_k P_k - gamma A,     mu_k = t_k^{-theta},

where ``P_k`` is the diagonal projection onto class ``k``. The operator is therefore affine in
``K + 1`` parameters, and a species table, the exponent ``theta`` and the dispersal distance
are all points of one parameter space.

Error certificate. Since the classes partition the pixels, ``I = sum_k P_k``, and

    M = sum_k (mu_k - 1 + q) P_k + (1 - q) L,      L = I - A / 8 >= 0,

a combination of positive semidefinite terms with coefficients at least ``q``. Fix a
reference parameter and let ``X = M(mu_ref, q_ref)``. Comparing coefficients term by term,

    M(mu, q) >= alpha X,    alpha = min( min_k (mu_k - 1 + q) / (mu_ref_k - 1 + q_ref),
                                         (1 - q) / (1 - q_ref) ),

so for every ``psi_N``, with ``r = s - M psi_N``,

    ||psi - psi_N||_X <= ||r||_{X^{-1}} / alpha.

This is the standard "min-theta" bound of the reduced basis literature. The Euclidean
bound ``||r||_2 / lambda_min`` is valid too, but it loses a factor of order ``1 / q`` because
reduced-basis residuals are rough, while ``lambda_min`` is set by smooth modes.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .network import DIRS, neighbour_values


@dataclass
class AffineNetwork:
    """The affine decomposition of ``M`` on one landscape with fixed habitat and domain."""

    classes: np.ndarray
    """Class index ``0..K-1`` of every active pixel; class ``K-1`` is habitat."""
    adjacency: sp.csr_matrix
    """0/1 adjacency of the 8-neighbour graph on active pixels."""
    source: np.ndarray
    """Source vector ``s`` on active pixels."""
    index: np.ndarray
    """Map ``(H, W) -> active index``, ``-1`` off the network."""
    codes: list[int]
    """Land-cover code of each non-habitat class, in class order."""

    @property
    def n_classes(self) -> int:
        """Number of classes, habitat included."""
        return int(self.classes.max()) + 1

    def matrix(self, mu: np.ndarray, gamma: float) -> sp.csr_matrix:
        """Return ``M(mu, gamma)``; ``mu`` has one entry per class."""
        return (sp.diags(mu[self.classes]) - gamma * self.adjacency).tocsr()

    def to_map(self, psi: np.ndarray) -> np.ndarray:
        """Scatter an active-pixel vector back to the raster."""
        out = np.zeros(self.index.shape)
        out[self.index >= 0] = psi[self.index[self.index >= 0]]
        return out


def build_affine(terrain: np.ndarray, habitat: np.ndarray, table: dict[int, float]
                 ) -> AffineNetwork:
    """Build the decomposition for one species: pixels with zero transmission are removed."""
    hab = habitat > 0
    trans = np.vectorize(lambda c: table.get(int(c), 0.0))(terrain)
    active = hab | (trans > 0)
    codes = sorted({int(c) for c in np.unique(terrain[active & ~hab])})
    lookup = {c: i for i, c in enumerate(codes)}
    cls = np.full(terrain.shape, len(codes), dtype=np.int64)
    off = active & ~hab
    cls[off] = np.vectorize(lookup.__getitem__)(terrain[off])
    index = -np.ones(terrain.shape, dtype=np.int64)
    index[active] = np.arange(int(active.sum()))
    rows, cols = [], []
    for dr, dc in DIRS:
        iv = neighbour_values(index.astype(float) + 1.0, dr, dc).astype(np.int64) - 1
        edge = active & (iv >= 0)
        rows.append(index[edge])
        cols.append(iv[edge])
    n = int(active.sum())
    r, c = np.concatenate(rows), np.concatenate(cols)
    adjacency = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    return AffineNetwork(classes=cls[active], adjacency=adjacency,
                         source=habitat[active].astype(float), index=index, codes=codes)


def class_mu(net: AffineNetwork, table: dict[int, float], theta: float) -> np.ndarray:
    """Return ``mu_k = t_k^{-theta}`` for each class, with ``mu = 1`` on habitat."""
    t = np.array([table[c] for c in net.codes] + [1.0])
    return t ** (-theta)


def coercivity_lb(mu: np.ndarray, q: float) -> float:
    """Lower bound ``min mu - (1 - q)`` on the smallest eigenvalue of ``M``."""
    return float(mu.min()) - (1.0 - q)


def truth_solve(net: AffineNetwork, mu: np.ndarray, q: float, rtol: float = 1e-11
                ) -> tuple[np.ndarray, int]:
    """Jacobi-preconditioned CG on ``M psi = s``; returns ``psi`` and the iteration count."""
    m = net.matrix(mu, (1.0 - q) / 8.0)
    dinv = 1.0 / mu[net.classes]
    count = [0]

    def cb(_: np.ndarray) -> None:
        count[0] += 1

    psi, info = spla.cg(m, net.source, rtol=rtol, maxiter=20_000,
                        M=sp.diags(dinv), callback=cb)
    if info != 0:
        raise RuntimeError(f"CG did not converge (info={info})")
    return psi, count[0]


def theta_terms(net: AffineNetwork, mu: np.ndarray, q: float) -> np.ndarray:
    """Coefficients ``(mu_k - 1 + q, ..., 1 - q)`` of the positive decomposition of ``M``."""
    return np.concatenate([mu - 1.0 + q, [1.0 - q]])


def min_theta(theta: np.ndarray, theta_ref: np.ndarray) -> float:
    """Coercivity constant of ``M`` relative to ``X``: the smallest coefficient ratio."""
    return float(np.min(theta / theta_ref))


class ReducedBasis:
    """Orthonormal basis ``Psi`` with offline blocks for online solves and dual residual norms.

    Terms ``a = 0..K-1`` are ``P_k`` and term ``K`` is ``L = I - A / 8``. Offline, the class
    stores ``Z_a = T_a Psi``, the Riesz representers ``R_a = X^{-1} Z_a`` and ``X^{-1} s``, and
    the Gram blocks ``G_ab = Z_a' R_b``. Online cost is ``O(K^2 N^2)``, independent of the
    number of pixels.
    """

    def __init__(self, net: AffineNetwork, mu_ref: np.ndarray, q_ref: float) -> None:
        self.net = net
        self.theta_ref = theta_terms(net, mu_ref, q_ref)
        n = net.source.size
        self.lap = (sp.eye(n) - net.adjacency / 8.0).tocsr()
        x = net.matrix(mu_ref, (1.0 - q_ref) / 8.0).tocsc()
        self.x_lu = spla.splu(x, permc_spec="MMD_AT_PLUS_A")
        self.x = x.tocsr()
        self.n_terms = net.n_classes + 1
        s = net.source
        self.xs = self.x_lu.solve(s)
        self.s_xs = float(s @ self.xs)
        self.basis = np.zeros((n, 0))
        self.z = [np.zeros((n, 0)) for _ in range(self.n_terms)]
        self.r = [np.zeros((n, 0)) for _ in range(self.n_terms)]
        self.gram = np.zeros((self.n_terms, self.n_terms, 0, 0))
        self.src = np.zeros(0)            # Psi' s
        self.s_r = np.zeros((self.n_terms, 0))   # s' R_a = (X^{-1} s)' Z_a
        self.class_gram = np.zeros((net.n_classes, 0, 0))   # Psi' P_k Psi
        self.lap_gram = np.zeros((0, 0))  # Psi' L Psi
        self.x_gram = np.zeros((0, 0))    # Psi' X Psi

    @property
    def size(self) -> int:
        """Basis dimension ``N``."""
        return self.basis.shape[1]

    def _apply_term(self, a: int, v: np.ndarray) -> np.ndarray:
        if a < self.net.n_classes:
            return np.where(self.net.classes == a, v, 0.0)
        return self.lap @ v

    def add(self, psi: np.ndarray) -> bool:
        """Add a snapshot after two passes of Gram--Schmidt; skip it if it is dependent."""
        v = psi.copy()
        for _ in range(2):
            v -= self.basis @ (self.basis.T @ v)
        norm = np.linalg.norm(v)
        if norm <= 1e-10 * np.linalg.norm(psi):
            return False
        v /= norm
        k = self.n_terms
        z_new = [self._apply_term(a, v) for a in range(k)]
        r_new = self.x_lu.solve(np.stack(z_new, axis=1))
        n_old = self.size
        self.basis = np.column_stack([self.basis, v])
        for a in range(k):
            self.z[a] = np.column_stack([self.z[a], z_new[a]])
            self.r[a] = np.column_stack([self.r[a], r_new[:, a]])
        gram = np.zeros((k, k, n_old + 1, n_old + 1))
        gram[:, :, :n_old, :n_old] = self.gram
        for a in range(k):
            for b in range(k):
                gram[a, b, :, n_old] = self.z[a].T @ r_new[:, b]
                gram[a, b, n_old, :] = z_new[a] @ self.r[b]
        self.gram = gram
        self.src = self.basis.T @ self.net.source
        self.s_r = np.stack([self.xs @ self.z[a] for a in range(k)])
        self.class_gram = np.stack([self.basis.T @ self.z[a] for a in range(k - 1)])
        self.lap_gram = self.basis.T @ self.z[k - 1]
        self.x_gram = self.basis.T @ (self.x @ self.basis)
        return True

    def solve(self, mu: np.ndarray, q: float) -> tuple[np.ndarray, float, float]:
        """Galerkin solve; return coefficients, the certified ``X``-norm error bound and
        ``||Psi c||_X``.
        """
        th = theta_terms(self.net, mu, q)
        m_n = np.tensordot(th[:-1], self.class_gram, axes=1) + th[-1] * self.lap_gram
        coef = np.linalg.solve(m_n, self.src)
        quad = np.einsum("abij,i,j->ab", self.gram, coef, coef)
        r2 = self.s_xs - 2.0 * th @ (self.s_r @ coef) + th @ quad @ th
        bound = np.sqrt(max(r2, 0.0)) / min_theta(th, self.theta_ref)
        x_norm = float(np.sqrt(max(coef @ self.x_gram @ coef, 0.0)))
        return coef, float(bound), x_norm

    def x_norm(self, v: np.ndarray) -> float:
        """Return ``||v||_X``."""
        return float(np.sqrt(v @ (self.x @ v)))

    def expand(self, coef: np.ndarray) -> np.ndarray:
        """Return ``Psi c`` on active pixels."""
        return self.basis @ coef


def relative_bound(bound: float, approx_norm: float) -> float:
    """Rigorous relative bound ``bound / (||psi_N|| - bound)``."""
    return bound / (approx_norm - bound) if approx_norm > bound else np.inf


def greedy(net: AffineNetwork, train: list[tuple[np.ndarray, float]], tol: float,
           max_size: int, mu_ref: np.ndarray, q_ref: float, log=print
           ) -> tuple[ReducedBasis, list[float]]:
    """Weak greedy: add the truth solve at the training point with the largest relative bound.

    Returns the basis and the largest certified relative ``X``-norm error after each step.
    """
    rb = ReducedBasis(net, mu_ref, q_ref)
    history: list[float] = []
    rb.add(truth_solve(net, *train[0])[0])
    while rb.size < max_size:
        rels = [relative_bound(*rb.solve(mu, q)[1:]) for mu, q in train]
        arg = int(np.argmax(rels))
        history.append(rels[arg])
        log(f"  N={rb.size:3d}  max certified rel. error over training set {rels[arg]:.2e}")
        if rels[arg] <= tol:
            break
        if not rb.add(truth_solve(net, *train[arg])[0]):
            break
    return rb, history
