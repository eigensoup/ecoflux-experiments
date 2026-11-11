"""Honest selection between one and two connectivity covariates.

Inside each outer fold, using only training cells and inner 5-fold spatial-block CV:

1. pick the network configuration by the smoothed rule of ``exp_ab_continuous.py``;
2. pick the habitat-amount scale (theta = 0) by raw inner CV;
3. choose among {network pick, habitat amount, network pick + habitat amount} by inner CV.

The outer held-out score of the chosen model is an honest estimate of the whole procedure.
The script also prints the choice made on all cells, which is the frozen choice for BBS.

Usage: ``uv run python -u exp_two_covariate.py <US-Conform root> <derived dir> [species,...]``
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, load_species
from exp_ab_continuous import available_configs, inner_scores, smoothed_pick
from exp_ab_nested import DISPERSAL, OUTPUTS, logged, stem
from exp_ab_select import INNER, score
from exp_habitat_amount import habitat_scales

MODELS = ("network pick", "habitat amount", "pick + habitat amount")


def inner_model_scores(effort, y, designs, idx, lat, lng) -> np.ndarray:
    """Inner spatial-block CV score of each design (list of (n, k) arrays) on cells ``idx``."""
    blocks = [f"{np.floor(a)}:{np.floor(b)}" for a, b in zip(lat[idx], lng[idx])]
    unique = sorted(set(blocks))
    order = np.random.default_rng(1).permutation(len(unique))
    fold_of = {b: int(order[i] % INNER) for i, b in enumerate(unique)}
    lab = np.array([fold_of[b] for b in blocks])
    e, yy = effort[idx], y[idx]
    tot = np.zeros(len(designs))
    for f in np.unique(lab):
        te = lab == f
        for k, x in enumerate(designs):
            tot[k] += score(e, yy, x[idx], ~te, te)[0]
    return tot


def choose(effort, y, net, ha, lt, ld, out_idx, idx, lat, lng):
    kb = smoothed_pick(lt, ld, out_idx, inner_scores(effort, y, net, idx, lat, lng))
    kh = int(inner_scores(effort, y, ha, idx, lat, lng).argmax())
    designs = [net[kb][:, None], ha[kh][:, None], np.column_stack([net[kb], ha[kh]])]
    m = int(inner_model_scores(effort, y, designs, idx, lat, lng).argmax())
    return kb, kh, m, designs


def outer_fold(fold, labels, effort, y, net, ha, lt, ld, out_idx, lat, lng):
    test, train = labels == fold, labels != fold
    kb, kh, m, designs = choose(effort, y, net, ha, lt, ld, out_idx, np.flatnonzero(train), lat, lng)
    held = [score(effort, y, x, train, test)[0] for x in designs]
    return {"chosen by inner CV": held[m], **dict(zip(MODELS, held))}, m


def main() -> None:
    root, derived = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    for species in (sys.argv[3].split(",") if len(sys.argv) > 3 else SPECIES):
        base = DISPERSAL[species]
        configs = available_configs(derived, species)
        scales = habitat_scales(derived, species)
        files = tuple(stem(t, d) + ".csv" for t, d in configs) + tuple(f"arm_b_t0_d{d:g}.csv" for d in scales)
        cells = load_species(root, species, derived=derived, arm_b_files=files)
        cov = cells.covariates
        cand = [(t, d, o) for t, d in configs for o in range(len(OUTPUTS))]
        names = [f"t{t:g} d{d:g} {OUTPUTS[o]}" for t, d, o in cand]
        net = [logged(cov[f"{stem(t, d)}:{OUTPUTS[o]}"]) for t, d, o in cand]
        ha = [logged(cov[f"arm_b_t0_d{d:g}:visits"]) for d in scales]
        lt = np.log2([t for t, _, _ in cand])
        ld = np.log2([d / base for _, d, _ in cand])
        out_idx = np.array([o for _, _, o in cand])
        ecolog = logged(cov["ecoscape"])
        print(f"{species}: n={len(cells.counts)}", flush=True)
        for scheme, labels in {"spatial blocks": block_folds(cells), "states": np.array(cells.state)}.items():
            folds = list(np.unique(labels))
            base_eff = np.array([score(cells.effort, cells.counts, None, labels != f, labels == f)[0] for f in folds])
            ref = np.array([score(cells.effort, cells.counts, ecolog[:, None], labels != f, labels == f)[0] for f in folds])
            job = partial(outer_fold, labels=labels, effort=cells.effort, y=cells.counts, net=net, ha=ha,
                          lt=lt, ld=ld, out_idx=out_idx, lat=cells.lat, lng=cells.lng)
            with ProcessPoolExecutor() as pool:
                res = list(pool.map(job, folds))
            print(f"  [{scheme}, {len(folds)} folds; gain over effort only (EcoScape log: {ref.sum() - base_eff.sum():+.1f})]")
            for arm in sorted(res[0][0], key=lambda a: -sum(r[0][a] for r in res)):
                s = np.array([r[0][arm] for r in res])
                print(f"    {arm:24s} {s.sum() - base_eff.sum():+8.1f}  folds beating EcoScape {int((s > ref).sum())}/{len(s)}")
            ms = [r[1] for r in res]
            print(f"    model chosen: " + ", ".join(f"{MODELS[k]} {ms.count(k)}" for k in range(3)), flush=True)
        kb, kh, m, _ = choose(cells.effort, cells.counts, net, ha, lt, ld, out_idx,
                              np.arange(len(cells.counts)), cells.lat, cells.lng)
        print(f"  [all cells] network '{names[kb]}', habitat amount d={scales[kh]:g}, model '{MODELS[m]}'\n", flush=True)


if __name__ == "__main__":
    main()
