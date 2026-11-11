"""The killed EcoScape network and its exact voltages and currents.

Pixels with positive permeability are vertices. A walker at ``u`` picks one of the eight
neighbours uniformly, survives the step with probability ``1 - q``, and survives arrival at
``v`` with probability ``p_v``; otherwise it dies (note, Definition ``def:walk``). With weights
``w = p`` this is the electrical network with conductances
``c_uv = (1 - q) / 8 * p_u * p_v`` and ground conductances ``kappa = w - sum_v c_uv``
(Lemma ``lem:network``). The voltage solves ``(W - C) phi = s``, the expected number of
crossings ``u -> v`` is ``c_uv phi_u``, and the current is ``c_uv (phi_u - phi_v)``
(Proposition ``prop:walk-current``).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# The eight neighbour offsets. Direction k and direction 7 - k are opposite.
DIRS: list[tuple[int, int]] = [
    (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
]


def neighbour_values(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Return ``b`` with ``b[r, c] = a[r + dr, c + dc]``, and ``0`` outside the box."""
    height, width = a.shape
    b = np.zeros_like(a)
    rs = slice(max(0, -dr), height - max(0, dr))
    cs = slice(max(0, -dc), width - max(0, dc))
    rt = slice(max(0, dr), height - max(0, -dr))
    ct = slice(max(0, dc), width - max(0, -dc))
    b[rs, cs] = a[rt, ct]
    return b


def step_probabilities(p: np.ndarray, q: float) -> np.ndarray:
    """Return the ``(8, H, W)`` array of probabilities of moving in each direction."""
    probs = np.stack([(1.0 - q) / 8.0 * neighbour_values(p, dr, dc) for dr, dc in DIRS])
    return probs * (p > 0)


@dataclass
class Exact:
    """Exact solution of the killed network for a source map."""

    phi: np.ndarray
    """Voltage, shape ``(H, W)``; zero off the network."""
    crossings: np.ndarray
    """Expected crossings ``u -> u + DIRS[k]``, shape ``(8, H, W)``."""
    visits: np.ndarray
    """Expected visits ``w * phi``, shape ``(H, W)``."""

    def net_flux(self) -> np.ndarray:
        """Return the net current across each edge ``(u, u + DIRS[k])`` for ``k < 4``."""
        return net_flux(self.crossings)


def net_flux(crossings: np.ndarray) -> np.ndarray:
    """Net flux on edges ``(u, u + DIRS[k])``, ``k < 4``, from directed crossings.

    Works on arrays whose last three axes are ``(8, H, W)``.
    """
    out = []
    for k in range(4):
        dr, dc = DIRS[k]
        back = crossings[..., 7 - k, :, :]
        # Crossings v -> u where v = u + DIRS[k], aligned at u.
        shifted = np.zeros_like(back)
        height, width = back.shape[-2:]
        rs = slice(max(0, -dr), height - max(0, dr))
        cs = slice(max(0, -dc), width - max(0, dc))
        rt = slice(max(0, dr), height - max(0, -dr))
        ct = slice(max(0, dc), width - max(0, -dc))
        shifted[..., rs, cs] = back[..., rt, ct]
        out.append(crossings[..., k, :, :] - shifted)
    return np.stack(out, axis=-3)


def solve_exact(p: np.ndarray, q: float, s: np.ndarray) -> Exact:
    """Solve ``(W - C) phi = s`` by a sparse direct solve."""
    height, width = p.shape
    active = p > 0
    index = -np.ones((height, width), dtype=np.int64)
    index[active] = np.arange(active.sum())
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    # Diagonal: the weights w = p.
    rows.append(index[active])
    cols.append(index[active])
    vals.append(p[active])
    for dr, dc in DIRS:
        pv = neighbour_values(p, dr, dc)
        iv = neighbour_values(index.astype(float) + 1.0, dr, dc).astype(np.int64) - 1
        edge = active & (pv > 0)
        rows.append(index[edge])
        cols.append(iv[edge])
        vals.append(-(1.0 - q) / 8.0 * p[edge] * pv[edge])
    n = int(active.sum())
    matrix = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    phi_active = spla.spsolve(matrix.tocsc(), s[active].astype(float))
    phi = np.zeros((height, width))
    phi[active] = phi_active
    crossings = step_probabilities(p, q) * (p * phi)[None, :, :]
    return Exact(phi=phi, crossings=crossings, visits=p * phi)


def synthetic_landscape(
    height: int, width: int, seed: int, matrix_low: float = 0.3, obstacle_frac: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Return a permeability map and a habitat map for testing.

    Habitat is a few rectangular blocks with ``p = 1``. The matrix has permeability uniform in
    ``[matrix_low, 0.95]``, and a fraction ``obstacle_frac`` of matrix pixels is impassable.
    """
    rng = np.random.default_rng(seed)
    p = rng.uniform(matrix_low, 0.95, size=(height, width))
    p[rng.random((height, width)) < obstacle_frac] = 0.0
    h = np.zeros((height, width))
    for _ in range(max(2, height * width // 400)):
        r, c = rng.integers(0, height - 4), rng.integers(0, width - 4)
        dr, dc = rng.integers(2, max(3, height // 6)), rng.integers(2, max(3, width // 6))
        h[r : r + dr, c : c + dc] = 1.0
    p[h > 0] = 1.0
    return p, h
