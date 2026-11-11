"""Is the killed network's lead over EcoScape connectivity, or habitat amount?

At ``theta = 0`` permeability is ``1`` everywhere, so the killed walk only smooths the habitat
map over the dispersal scale ``d``: a habitat-amount covariate with no landscape resistance.
Inside each outer fold this script picks ``d`` for that family by inner spatial-block CV
(``HA*``), and compares it with the network family (theta > 0) picked by the smoothed inner-CV
rule of ``exp_ab_continuous.py`` (``B*``), with the default network, and with a model that
gets both picks as two covariates (``B* + HA*``).

Usage: ``uv run python -u exp_habitat_amount.py <US-Conform root> <derived dir> [species,...]``
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from ecoqs.validation import SPECIES, block_folds, load_species
from exp_ab_continuous import PATTERN, available_configs, inner_scores, smoothed_pick
from exp_ab_nested import DISPERSAL, OUTPUTS, logged, stem
from exp_ab_select import score


def habitat_scales(derived: Path, species: str) -> list[float]:
    sets = []
    for state in sorted((derived / species).glob("US-*")):
        sets.append({float(m.group(2)) for f in state.glob("arm_b_t0_d*.csv")
                     if (m := PATTERN.match(f.name))})
    return sorted(set.intersection(*sets))


def outer_fold(fold, labels, effort, y, net, ha, default, lt, ld, out_idx, lat, lng):
    test, train = labels == fold, labels != fold
    idx = np.flatnonzero(train)
    kb = smoothed_pick(lt, ld, out_idx, inner_scores(effort, y, net, idx, lat, lng))
    kh = int(inner_scores(effort, y, ha, idx, lat, lng).argmax())
    both = np.column_stack([net[kb], ha[kh]])
    return {"B default": score(effort, y, default[:, None], train, test)[0],
            "B* (network, smoothed inner CV)": score(effort, y, net[kb][:, None], train, test)[0],
            "HA* (habitat amount, inner CV)": score(effort, y, ha[kh][:, None], train, test)[0],
            "B* + HA*": score(effort, y, both, train, test)[0]}, (kb, kh)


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
        net = [logged(cov[f"{stem(t, d)}:{OUTPUTS[o]}"]) for t, d, o in cand]
        ha = [logged(cov[f"arm_b_t0_d{d:g}:visits"]) for d in scales]
        lt = np.log2([t for t, _, _ in cand])
        ld = np.log2([d / base for _, d, _ in cand])
        out_idx = np.array([o for _, _, o in cand])
        default = logged(cov[f"{stem(1.0, base)}:visits"])
        ecolog = logged(cov["ecoscape"])
        print(f"{species}: n={len(cells.counts)}; habitat-amount scales d = {[f'{d:g}' for d in scales]}", flush=True)
        for scheme, labels in {"spatial blocks": block_folds(cells), "states": np.array(cells.state)}.items():
            folds = list(np.unique(labels))
            ref = np.array([score(cells.effort, cells.counts, ecolog[:, None], labels != f, labels == f)[0]
                            for f in folds])
            job = partial(outer_fold, labels=labels, effort=cells.effort, y=cells.counts, net=net, ha=ha,
                          default=default, lt=lt, ld=ld, out_idx=out_idx, lat=cells.lat, lng=cells.lng)
            with ProcessPoolExecutor() as pool:
                results = list(pool.map(job, folds))
            print(f"  [{scheme}, {len(folds)} folds; gains vs A_ecoscape (log)]")
            for arm in sorted(results[0][0], key=lambda a: -sum(r[0][a] for r in results)):
                s = np.array([r[0][arm] for r in results])
                print(f"    {arm:34s} vs A(log): {s.sum() - ref.sum():+8.1f}  folds beating A(log): {int((s > ref).sum())}/{len(s)}")
            kh = [r[1][1] for r in results]
            common = max(set(kh), key=kh.count)
            print(f"    HA* picks most common d = {scales[common]:g} ({kh.count(common)}/{len(kh)})", flush=True)


if __name__ == "__main__":
    main()
