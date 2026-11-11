"""Coupled splits under nonlinear dynamics: bias, variance and the mean-field limit.

Usage: ``uv run python exp_nl_randomness.py``. Output: results_nl_randomness.txt.

For linear dynamics every mean-correct split is unbiased (note, Proposition ``prop:unbiased``).
For the nonlinear models of ``ecoqs.nonlinear`` that argument fails: the kernel depends on the
counts, so a split that changes the fluctuations can change the mean. This script measures
that effect on a synthetic landscape.

Models (``s = 0.2`` settlement per step, ``d = 6``, so ``q = 1.5 / 36``):

* ``linear``: ``K = inf`` (control: every scheme must be unbiased);
* ``capacity K=1`` and ``capacity K=0.5``: carrying capacity of 1 or 0.5 units per habitat pixel;
* ``crowding C=0.5``: crowding mortality, no capacity.

For each model and ``N`` walkers born per habitat pixel, the reference is ``independent`` with
``2R`` replicates. Each other scheme runs ``R`` replicates (``rotor`` is deterministic: one).
Reported, for the settled map ``S`` (per unit):

* ``map bias``: ``sum_x |E_scheme S(x) - E_ind S(x)| / sum_x E_ind S(x)``, against the noise floor
  ``floor`` of the same statistic between the two halves of the independent replicates;
* ``total bias``: the relative difference in mean total settled population, with its z-score;
* ``var(total)``: the ratio of variances of the total, scheme over independent;
* ``var(pixel)``: the median over habitat pixels of the per-pixel variance ratio;
* ``mean-field gap``: ``sum |E_ind S - S_mf| / sum S_mf`` (with its noise level, about half the
  floor, since the reference averages ``2R`` runs) and the relative gap in the total, with its
  z-score: the distance of the finite-``N`` model from its deterministic ``N -> inf`` limit.

With ``N = 1`` and ``K = 0.5`` the capacity is below one walker, so integer walkers fill a
pixel with one settler: the run equals ``K = 1`` at ``N = 1``.
"""

import time
from pathlib import Path

import numpy as np

from ecoqs.out import out_path
from ecoqs.network import synthetic_landscape
from ecoqs.nonlinear import Model, mean_field, simulate

OUT = out_path("results_nl_randomness.txt")
R = 400


def rel_l1(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(a - b).sum() / ref.sum())


def main() -> None:
    t0 = time.time()
    lines: list[str] = []

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    p, h = synthetic_landscape(64, 64, seed=0)
    hab = h > 0
    base = dict(p=p, h=h, q=1.5 / 36, s=0.2)
    models = {
        "linear": Model(**base),
        "capacity K=1": Model(**base, K=1.0),
        "capacity K=0.5": Model(**base, K=0.5),
        "crowding C=0.5": Model(**base, C=0.5),
    }
    emit(f"Synthetic 64x64 landscape, {int(hab.sum())} habitat pixels; R = {R} replicates per "
         f"scheme, {2 * R} for the independent reference.")
    for name, model in models.items():
        mf = mean_field(model).settled[0]
        emit(f"\n{name}: mean-field settled total {mf.sum():.1f} units")
        for N in (1, 4, 16):
            ind = simulate(model, N, 2 * R, "independent", seed=1).settled
            m_ind = ind.mean(0)
            half_a, half_b = ind[:R].mean(0), ind[R:].mean(0)
            tot_ind = ind.sum((1, 2))
            floor = rel_l1(half_a, half_b, m_ind)
            v_ind = ind.var(0, ddof=1)
            mf_z = (tot_ind.mean() - mf.sum()) / (tot_ind.std(ddof=1) / np.sqrt(2 * R))
            emit(f"  N={N:<3} total {tot_ind.mean():.2f} ± {tot_ind.std(ddof=1):.2f} (sd)   "
                 f"mean-field gap: map {rel_l1(m_ind, mf, mf):.4f} (noise ~{floor / 2:.4f}), "
                 f"total {100 * (tot_ind.mean() / mf.sum() - 1):+.2f}% (z {mf_z:+.1f})   noise floor {floor:.4f}")
            for scheme in ("residual", "systematic", "rotor"):
                reps = 1 if scheme == "rotor" else R
                sim = simulate(model, N, reps, scheme, seed=2).settled
                m = sim.mean(0)
                tot = sim.sum((1, 2))
                bias = rel_l1(m, m_ind, m_ind)
                if reps > 1:
                    se = np.sqrt(tot.var(ddof=1) / reps + tot_ind.var(ddof=1) / (2 * R))
                    z = (tot.mean() - tot_ind.mean()) / se
                    vt = tot.var(ddof=1) / tot_ind.var(ddof=1)
                    vp = sim.var(0, ddof=1)
                    ok = hab & (v_ind > 0)
                    vpx = float(np.median(vp[ok] / v_ind[ok]))
                    rb = 100 * (tot.mean() / tot_ind.mean() - 1)
                    emit(f"    {scheme:<11} map bias {bias:.4f}   total bias {rb:+.2f}% (z {z:+6.2f})   "
                         f"var(total) {vt:.3f}   var(pixel) {vpx:.3f}")
                else:
                    one = rel_l1(ind[0], m_ind, m_ind)
                    z = (tot[0] - tot_ind.mean()) / (tot_ind.std(ddof=1) / np.sqrt(2 * R))
                    rb = 100 * (tot[0] / tot_ind.mean() - 1)
                    emit(f"    {scheme:<11} map error {bias:.4f} (one independent run: {one:.4f})   "
                         f"total off by {rb:+.2f}% ({z:+.1f} s.e. of the reference mean)")
    emit(f"\nTotal time {time.time() - t0:.0f} s.")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
