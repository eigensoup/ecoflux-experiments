"""Nonlinear walker models on the killed EcoScape network.

The linear model of ``walkers.py`` moves each walker with a fixed kernel ``Q``. Here the kernel
depends on the state, so expected counts no longer follow a linear recursion and the
unbiasedness of coupled splits (note, Proposition ``prop:unbiased``) no longer applies.

**Settlement with a carrying capacity.** ``N`` walkers are born on every habitat pixel. In each
step a walker at pixel ``x`` settles there with probability

    sigma(x) = s * h(x) * max(0, 1 - S(x) / (K N)),

where ``S(x)`` is the number already settled at ``x``, and otherwise moves by the killed walk
(eight neighbours, or death). ``K = inf`` is linear (settlement at a constant rate ``s``).
Finite ``K`` makes settlement fill up: later arrivals find occupied habitat and keep moving.

**Crowding mortality (optional).** A walker survives the step's move with an extra factor
``exp(-n(x) / (C N))``, where ``n(x)`` is the number currently at ``x``.

Destinations, in order: the eight moves of ``network.DIRS``, then settle, then death.

Two ways to run the model:

* ``simulate``: integer walkers with a split scheme (``independent``, ``residual``,
  ``systematic`` or ``rotor``, as in ``walkers.Simulator``, generalized to any number of
  destinations and to probabilities that change every step);
* ``mean_field``: the deterministic recursion on expected counts, the ``N -> inf`` limit.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .network import DIRS, step_probabilities
from .walkers import shift_to_target

SETTLE, DEATH = 8, 9
NDEST = 10


@dataclass
class Model:
    """A settlement model on one landscape."""

    p: np.ndarray
    """Permeability (already raised to any exponent)."""
    h: np.ndarray
    """Habitat indicator."""
    q: float
    """Killing rate per step."""
    s: float
    """Settlement probability per step on empty habitat."""
    K: float = np.inf
    """Carrying capacity per habitat pixel, in units of ``N`` walkers."""
    C: float = np.inf
    """Crowding scale, in units of ``N`` walkers; ``inf`` disables crowding mortality."""


class Kernel:
    """State-dependent destination probabilities for a model, as torch tensors."""

    def __init__(self, model: Model, N: float, device: torch.device, dtype: torch.dtype) -> None:
        self.m, self.N = model, N
        moves = torch.as_tensor(step_probabilities(model.p, model.q), device=device, dtype=dtype)
        self.moves = moves  # (8, H, W)
        self.h = torch.as_tensor(model.h > 0, device=device, dtype=dtype)

    def probs(self, n: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Destination probabilities ``(B, 10, H, W)`` given counts ``n`` and settled ``S``."""
        m = self.m
        if np.isinf(m.K):
            sigma = m.s * self.h.expand_as(S)
        else:
            sigma = m.s * self.h * (1.0 - S / (m.K * self.N)).clamp(0.0, 1.0)
        go = (1.0 - sigma)[:, None] * self.moves[None]
        if not np.isinf(m.C):
            go = go * torch.exp(-n / (m.C * self.N))[:, None]
        death = (1.0 - sigma - go.sum(1)).clamp_min(0.0)
        return torch.cat([go, sigma[:, None], death[:, None]], 1)


def split(n: torch.Tensor, probs: torch.Tensor, scheme: str, gen: torch.Generator,
          state: dict) -> torch.Tensor:
    """Split integer counts ``n`` ``(B, H, W)`` among ``probs.shape[1]`` destinations.

    Every scheme is mean-correct: ``E[moves | n, probs] = n * probs``.
    """
    k = probs.shape[1]
    nf = n
    if scheme == "independent":
        remaining = nf.clone()
        mass = torch.ones_like(nf)
        out = []
        for j in range(k - 1):
            pj = (probs[:, j] / mass.clamp_min(1e-300)).clamp(0.0, 1.0)
            mj = torch.binomial(remaining, pj.contiguous(), generator=gen)
            out.append(mj)
            remaining = remaining - mj
            mass = mass - probs[:, j]
        out.append(remaining)
        return torch.stack(out, 1)
    expected = nf[:, None] * probs
    if scheme in ("residual", "rotor"):
        floor = torch.floor(expected)
        frac = expected - floor
        rest = torch.round(nf - floor.sum(1))
        counts = floor
        if scheme == "residual":
            total = frac.sum(1, keepdim=True).clamp_min(1e-300)
            cum = torch.cumsum(frac, 1) / total
            u = torch.rand((n.shape[0], k - 1) + tuple(n.shape[1:]), generator=gen,
                           device=n.device, dtype=n.dtype)
            for j in range(k - 1):
                use = (rest > j).to(n.dtype)
                cat = (u[:, j, None] >= cum).sum(1).clamp_max(k - 1)
                counts.scatter_add_(1, cat[:, None], use[:, None])
            return counts
        deficit = state.get("deficit")
        if deficit is None or deficit.shape != expected.shape:
            deficit = torch.zeros_like(expected)
        seat = frac / rest[:, None].clamp_min(1.0)
        for j in range(k - 1):
            use = (rest > j).to(n.dtype)[:, None]
            deficit = deficit + use * seat
            choice = torch.nn.functional.one_hot(deficit.argmax(1), k).permute(
                0, 3, 1, 2).to(n.dtype) * use
            deficit = deficit - choice
            counts = counts + choice
        state["deficit"] = deficit
        return counts
    if scheme == "systematic":
        u = torch.rand(n.shape, generator=gen, device=n.device, dtype=n.dtype)
        cum = torch.cumsum(expected, 1)
        cum[:, -1] = nf
        upper = torch.ceil(cum - u[:, None])
        lower = torch.cat([torch.ceil(-u)[:, None], upper[:, :-1]], 1)
        return upper - lower
    raise ValueError(scheme)


@dataclass
class Output:
    settled: np.ndarray
    """Settled walkers per unit (divided by ``N``), shape ``(B, H, W)``."""
    visits: np.ndarray
    """Visits per unit, shape ``(B, H, W)``."""
    steps: int


def _move(z: torch.Tensor) -> torch.Tensor:
    n = torch.zeros_like(z[:, 0])
    for j, (dr, dc) in enumerate(DIRS):
        n = n + shift_to_target(z[:, j], dr, dc)
    return n


def simulate(model: Model, N: int, replicates: int, scheme: str, seed: int = 0,
             device: str = "cpu", dtype: torch.dtype = torch.float64,
             tail: float = 1e-6, max_steps: int = 100_000) -> Output:
    """Integer walkers: ``N`` born per habitat pixel; run until fewer than ``tail`` of them move."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    kern = Kernel(model, N, dev, dtype)
    born = torch.as_tensor(np.rint(N * (model.h > 0) * (model.p > 0)), device=dev, dtype=dtype)
    n = born[None].repeat(replicates, 1, 1)
    S = torch.zeros_like(n)
    visits = torch.zeros_like(n)
    start = float(born.sum())
    state: dict = {}
    steps = 0
    while steps < max_steps and float(n.sum()) > tail * start * replicates:
        visits += n
        z = split(n, kern.probs(n, S), scheme, gen, state)
        S = S + z[:, SETTLE]
        n = _move(z)
        steps += 1
    return Output((S / N).cpu().numpy(), (visits / N).cpu().numpy(), steps)


def mean_field(model: Model, device: str = "cpu", dtype: torch.dtype = torch.float64,
               tail: float = 1e-6, max_steps: int = 100_000) -> Output:
    """Deterministic recursion on expected counts per unit (the ``N -> inf`` limit)."""
    dev = torch.device(device)
    kern = Kernel(model, 1.0, dev, dtype)
    n = torch.as_tensor(((model.h > 0) & (model.p > 0)).astype(float), device=dev, dtype=dtype)[None]
    S = torch.zeros_like(n)
    visits = torch.zeros_like(n)
    start = float(n.sum())
    steps = 0
    while steps < max_steps and float(n.sum()) > tail * start:
        visits += n
        z = n[:, None] * kern.probs(n, S)
        S = S + z[:, SETTLE]
        n = _move(z)
        steps += 1
    return Output(S.cpu().numpy(), visits.cpu().numpy(), steps)
