"""GPU-parallel walker simulation on the killed EcoScape network.

Each pixel holds an integer number of walkers. In one step every pixel splits its walkers
among its eight neighbours and death, all pixels at once. Three split schemes are
implemented (note, Example ``ex:splits`` and Section ``sec:lattice``):

* ``independent``: the exact law of independent walkers, by a chain of binomial draws.
* ``residual``: ``floor(n Q(v, d))`` walkers go deterministically to each destination, and
  the remaining ``R < 9`` walkers go by independent categorical draws with law proportional
  to the fractional parts. Proved no noisier than ``independent`` for every visit and
  crossing output (Lean: ``residual_lattice_variance_le``, ``residual_netflux_variance_le``).
* ``systematic``: one uniform per pixel, systematic resampling. Mean-correct, but not
  dominated (Lean: ``systematic_not_dominated``).
* ``rotor``: no randomness. The floor part is as in ``residual``; the remaining ``R < 9``
  walkers are assigned by a per-pixel deficit counter ``D(v, d)`` (Tijdeman's chairman
  assignment): each of the ``R`` seats adds ``frac_d / R`` to ``D(v, .)`` and sends one walker
  to the destination of largest deficit, which then loses ``1``. Hence the number of walkers
  sent ``v -> d`` up to any time differs from ``sum_t n_t(v) Q(v, d)`` by ``D(v, d)``, and
  ``sum_d D = 0``, ``D > -1``, so ``|D| < 8``. The run is bit-reproducible.

Uniforms for ``residual`` and ``systematic`` come either from torch or from the
pairwise-independent affine hash ``(a * label + b) mod P`` with two random field elements
per step and replicate (note, Proposition ``prop:affine``).

The simulation records directed crossings per direction and visits per pixel. Divided by
the number of walkers per unit source, their expectations are the exact quantities of
``network.solve_exact``.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .network import DIRS, step_probabilities

# Mersenne prime 2**31 - 1: products of two residues fit in int64.
HASH_PRIME = 2**31 - 1
SCHEMES = ("independent", "residual", "systematic", "rotor")


def shift_to_target(a: torch.Tensor, dr: int, dc: int) -> torch.Tensor:
    """Return ``b`` with ``b[..., r + dr, c + dc] = a[..., r, c]``; mass leaving the box is lost."""
    height, width = a.shape[-2:]
    b = torch.zeros_like(a)
    rs = slice(max(0, -dr), height - max(0, dr))
    cs = slice(max(0, -dc), width - max(0, dc))
    rt = slice(max(0, dr), height - max(0, -dr))
    ct = slice(max(0, dc), width - max(0, -dc))
    b[..., rt, ct] = a[..., rs, cs]
    return b


class Uniforms:
    """Source of uniforms in ``(0, 1)``, either torch or the affine hash."""

    def __init__(self, kind: str, generator: torch.Generator, device: torch.device,
                 dtype: torch.dtype) -> None:
        """Create a source of the given kind (``torch`` or ``hash``)."""
        if kind not in ("torch", "hash"):
            raise ValueError(kind)
        self.kind = kind
        self.generator = generator
        self.device = device
        self.dtype = dtype
        self.labels: torch.Tensor | None = None

    def draw(self, shape: tuple[int, ...]) -> torch.Tensor:
        """Draw uniforms of shape ``(B, slots, H, W)``; replicates use independent keys."""
        if self.kind == "torch":
            return torch.rand(shape, generator=self.generator, device=self.device,
                              dtype=self.dtype)
        batch = shape[0]
        count = int(np.prod(shape[1:]))
        if count >= HASH_PRIME:
            raise ValueError("too many labels for the hash prime")
        if self.labels is None or self.labels.numel() != count:
            self.labels = torch.arange(count, device=self.device, dtype=torch.int64)
        # Two random field elements per replicate and step.
        ab = torch.randint(0, HASH_PRIME, (batch, 2), generator=self.generator,
                           device=self.device, dtype=torch.int64)
        values = (ab[:, :1] * self.labels[None, :] + ab[:, 1:]) % HASH_PRIME
        return ((values.to(self.dtype) + 0.5) / HASH_PRIME).reshape(shape)


@dataclass
class Result:
    """Accumulated outputs of a simulation, per replicate."""

    crossings: np.ndarray
    """Directed crossings per unit source, shape ``(B, 8, H, W)``."""
    visits: np.ndarray
    """Visits per unit source, shape ``(B, H, W)``."""
    steps: int
    """Number of steps until every walker had died."""
    uniforms_per_step_pixel: float
    """Mean number of uniforms drawn per pixel per step."""


class Simulator:
    """Batched walker simulation for a fixed landscape."""

    def __init__(self, p: np.ndarray, q: float, device: str = "cpu",
                 dtype: torch.dtype = torch.float64) -> None:
        """Precompute step probabilities, shape ``(9, H, W)``, with death last."""
        self.device = torch.device(device)
        self.dtype = dtype
        moves = torch.as_tensor(step_probabilities(p, q), device=self.device, dtype=dtype)
        death = (1.0 - moves.sum(0)).clamp_min(0.0)
        self.probs = torch.cat([moves, death[None]], 0)
        self.active = torch.as_tensor(p > 0, device=self.device)
        self.deficit: torch.Tensor | None = None
        self.max_deficit = 0.0

    def split(self, n: torch.Tensor, scheme: str, uniforms: Uniforms) -> tuple[torch.Tensor, int]:
        """Split counts ``n`` of shape ``(B, H, W)``; return moves ``(B, 9, H, W)`` and uniforms used."""
        probs = self.probs[None]
        nf = n.to(self.dtype)
        if scheme == "independent":
            remaining = nf.clone()
            mass = torch.ones_like(nf)
            out = []
            for k in range(8):
                pk = (probs[:, k] / mass.clamp_min(1e-300)).clamp(0.0, 1.0).expand_as(nf)
                mk = torch.binomial(remaining, pk.contiguous(), generator=uniforms.generator)
                out.append(mk)
                remaining = remaining - mk
                mass = mass - probs[:, k]
            out.append(remaining)
            return torch.stack(out, 1), 0
        expected = nf[:, None] * probs
        if scheme == "residual":
            floor = torch.floor(expected)
            frac = expected - floor
            rest = nf - floor.sum(1)
            cum = torch.cumsum(frac, 1)
            cum = cum / cum[:, -1:].clamp_min(1e-300)
            # At most 8 random draws: R < 9 destinations.
            u = uniforms.draw((n.shape[0], 8) + tuple(n.shape[1:]))
            counts = floor
            for j in range(8):
                use = (rest > j).to(self.dtype)
                category = (u[:, j, None] >= cum).sum(1).clamp_max(8)
                counts = counts + use[:, None] * torch.nn.functional.one_hot(
                    category, 9).permute(0, 3, 1, 2).to(self.dtype)
            return counts, 8
        if scheme == "systematic":
            u = uniforms.draw((n.shape[0], 1) + tuple(n.shape[1:]))[:, 0]
            cum = torch.cumsum(expected, 1)
            cum[:, -1] = nf
            upper = torch.ceil(cum - u[:, None])
            lower = torch.cat([torch.zeros_like(upper[:, :1]), upper[:, :-1]], 1)
            lower[:, 0] = torch.ceil(-u)
            return upper - lower, 1
        if scheme == "rotor":
            floor = torch.floor(expected)
            frac = expected - floor
            rest = nf - floor.sum(1)
            if self.deficit is None or self.deficit.shape != expected.shape:
                self.deficit = torch.zeros_like(expected)
            seat = frac / rest[:, None].clamp_min(1.0)
            counts = floor
            for j in range(8):
                use = (rest > j).to(self.dtype)[:, None]
                self.deficit = self.deficit + use * seat
                choice = torch.nn.functional.one_hot(
                    self.deficit.argmax(1), 9).permute(0, 3, 1, 2).to(self.dtype) * use
                self.deficit = self.deficit - choice
                counts = counts + choice
            self.max_deficit = max(self.max_deficit, float(self.deficit.abs().max()))
            return counts, 0
        raise ValueError(scheme)

    def run(self, source: np.ndarray, walkers_per_unit: int, replicates: int, scheme: str,
            rng: str = "torch", seed: int = 0, max_steps: int = 100_000) -> Result:
        """Seed ``walkers_per_unit * source`` walkers and run until every walker has died."""
        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.deficit, self.max_deficit = None, 0.0
        uniforms = Uniforms(rng, generator, self.device, self.dtype)
        s = torch.as_tensor(np.rint(source * walkers_per_unit), device=self.device,
                            dtype=self.dtype) * self.active
        n = s[None].repeat(replicates, 1, 1)
        crossings = torch.zeros((replicates, 8) + tuple(n.shape[1:]), device=self.device,
                                dtype=self.dtype)
        visits = torch.zeros_like(n)
        steps = 0
        drawn = 0
        while steps < max_steps and bool(n.sum() > 0):
            visits += n
            moves = self.split(n, scheme, uniforms)
            m, used = moves
            drawn += used
            crossings += m[:, :8]
            n = torch.zeros_like(n)
            for k, (dr, dc) in enumerate(DIRS):
                n += shift_to_target(m[:, k], dr, dc)
            steps += 1
        scale = 1.0 / walkers_per_unit
        return Result(
            crossings=(crossings * scale).cpu().numpy(),
            visits=(visits * scale).cpu().numpy(),
            steps=steps,
            uniforms_per_step_pixel=drawn / max(steps, 1),
        )
