"""Diagnose in-fold tuning for Steller's Jay: fold seeds, and region-specific best configurations (Pacific Northwest vs rest). Run: uv run python diag_stejay.py"""
import sys; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from exp_ab_nested import logged, stem, OUTPUTS
from ecoqs.validation import block_folds, fold_loglik, load_species, Cells
import dataclasses
root = Path("~/Data/ecoscape/extracted/data/US-Conform").expanduser()
derived = Path("~/Data/ecoscape/derived").expanduser()
D = 22.0; TH, SC = (0.25, 0.5, 1, 2, 4), (0.25, 0.5, 1, 2)
configs = [(t, D * s) for t in TH for s in SC]
cells = load_species(root, "stejay", derived=derived, arm_b_files=tuple(stem(t, d) + ".csv" for t, d in configs))
cov = cells.covariates; names = [f"t{t:g} d{d:g} {o}" for t, d in configs for o in OUTPUTS]
def col(n):
    t, d, o = n.split(); return logged(cov[f"{stem(float(t[1:]), float(d[1:]))}:{o}"])
X = {n: col(n) for n in names}; dflt = "t1 d22 visits"
ecol = logged(cov["ecoscape"])
print("== check 1: fold seeds (spatial blocks, gain vs default; vs EcoScape log) ==")
for seed in range(6):
    lab = block_folds(cells, seed=seed)
    r = {n: fold_loglik(cells, X[n], lab) for n in names}
    te = np.array([r[n][0] for n in names]); tr = np.array([r[n][1] for n in names])
    pick = tr.argmax(0); di = names.index(dflt); k = te.shape[1]
    e = fold_loglik(cells, ecol, lab)[0].sum()
    tuned = te[pick, range(k)].sum()
    from collections import Counter
    c = Counter(names[i] for i in pick).most_common(2)
    print(f"seed {seed}: tuned-default {tuned-te[di].sum():+6.1f}  tuned-EcoLog {tuned-e:+6.1f}  default-EcoLog {te[di].sum()-e:+6.1f}  picks {c}")
print("== check 2: regions (spatial-block CV within region, gain vs default) ==")
st = np.array(cells.state)
def sub(mask):
    f = {fl.name: (getattr(cells, fl.name)[mask] if isinstance(getattr(cells, fl.name), np.ndarray) and len(getattr(cells, fl.name)) == len(mask)
          else [x for x, m in zip(getattr(cells, fl.name), mask) if m] if isinstance(getattr(cells, fl.name), list) else getattr(cells, fl.name))
         for fl in dataclasses.fields(cells)}
    f["covariates"] = {k: v[mask] for k, v in cells.covariates.items()}
    return Cells(**f)
for reg, mask in [("PNW (WA, OR)", np.isin(st, ["US-WA", "US-OR"])), ("rest", ~np.isin(st, ["US-WA", "US-OR"]))]:
    c = sub(mask); lab = block_folds(c)
    sc = {n: fold_loglik(c, X[n][mask], lab)[0].sum() for n in names}
    base = sc[dflt]; top = sorted(sc, key=lambda n: -sc[n])[:4]
    print(f"{reg}: n={mask.sum()}  top: " + ", ".join(f"{n} {sc[n]-base:+.1f}" for n in top)
          + f" | t4 d5.5 current {sc['t4 d5.5 current']-base:+.1f}, t0.25 d11 visits {sc['t0.25 d11 visits']-base:+.1f}")
