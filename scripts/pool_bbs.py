"""Pooled BBS accuracy across species: one estimate, with a 95% interval, per comparison of two arms.

Per species and test period, out-of-fold predictions are recomputed exactly as the experiment's own
scoring does (negative binomial on effort plus the logged covariate, 10 spatial-block folds of
1-degree cells), giving each route's held-out log-likelihood under each arm. A comparison A - R is
then summarised over all species and both periods as

* total dLL: the sum over routes of LL_A - LL_R (weights species by their number of routes), and
* mean dLL per route, species weighted equally (the mean over species of each species' mean),

with 95% intervals from a cluster bootstrap (2000 draws) that resamples 1-degree cells jointly
across species and periods, since species share routes and periods share routes. Also: the number
of species-periods with dLL > 0, and per-species totals as a check against the experiment's report.

Modes:

* ``ecoscape <run out dir>``: ``ecoscape-new`` per-route tables (routes_ecoscape_<tag>_<sp>.csv);
  effort = log runs + log valid stops, routes with >= 40 valid stops and habitat on some stop, as in
  ``exp_bbs_compare.evaluate``. Adds a per-state breakdown of network default - EcoScape.
* ``layers <layers dir> <experiment C out dir> <species.csv>``: experiment C (``bbs_cov_600m.csv``,
  route response, effort = log runs; arms frozen on P0). Adds pooled estimates per habitat group.

Writes results_pooled_<mode>.txt in out/.
"""

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecoqs.metrics import heldout_predictions, nb_logpmf
from ecoqs.out import out_path
from exp_ab_nested import logged
from exp_bbs import blocks

PERIODS = ("P1", "P2")
B = 2000


def heldout_ll(effort, y, covs: dict[str, np.ndarray], lat, lng) -> dict[str, np.ndarray]:
    """Per-route held-out NB log-likelihood for effort only and each arm."""
    lab = blocks(lat, lng)
    out = {"effort only": nb_logpmf(y, *heldout_predictions(effort, y, None, lab)[:2])}
    for n, x in covs.items():
        mu, alpha, _ = heldout_predictions(effort, y, logged(x)[:, None], lab)
        out[n] = nb_logpmf(y, mu, alpha)
    return out


def load_ecoscape(run_out: Path):
    recs = []  # (species, state, period, lat, lng, {arm: LL})
    for f in sorted(run_out.glob("routes_ecoscape_*_*.csv")):
        sp = f.stem.rsplit("_", 1)[1]
        rows = list(csv.DictReader(f.open()))
        arms = [c for c in rows[0] if c not in ("route", "state", "lat", "lng", "n_valid", "hab_max")
                and not c.startswith(("runs_", "y_")) and c != "habitat amount"]
        for p in PERIODS:
            rs = [r for r in rows if r[f"runs_{p}"] and int(float(r["n_valid"])) >= 40 and float(r["hab_max"]) > 0]
            y = np.array([float(r[f"y_{p}"]) for r in rs])
            runs = np.array([float(r[f"runs_{p}"]) for r in rs])
            nv = np.array([float(r["n_valid"]) for r in rs])
            lat, lng = np.array([float(r["lat"]) for r in rs]), np.array([float(r["lng"]) for r in rs])
            ll = heldout_ll(np.column_stack([np.log(runs), np.log(nv)]), y,
                            {a: np.array([float(r[a]) for r in rs]) for a in arms}, lat, lng)
            for i, r in enumerate(rs):
                recs.append((sp, r["state"], p, lat[i], lng[i], {a: ll[a][i] for a in ll}))
    return recs


def load_layers(layers: Path, c_out: Path, table: Path):
    recs, group = [], {}
    for row in csv.DictReader(table.open()):
        sp = row["key"]
        suffix = os.environ.get("COV_SUFFIX", "_600m")  # "" for 300 m, "_600m_wide" for the wider grid
        f = layers / sp / f"bbs_cov{suffix}.csv"
        res = list(c_out.glob(f"results_layers_{sp}{suffix}.txt"))
        if not f.exists() or not res:
            continue
        m = re.search(r"frozen: network (net \S+ t[\d.]+ d[\d.]+), habitat amount (ha d[\d.]+)", res[0].read_text())
        if not m:
            continue
        group[sp] = row["group"]
        cols = {"habitat fraction": "habitat fraction", "habitat amount": m[2], "network": m[1],
                "network default": f"net iucn t1 d{round(float(row['dispersal_px']), 2):g}"}
        rows = list(csv.DictReader(f.open()))
        for p in PERIODS:
            rs = [r for r in rows if r[f"runs_{p}"] and int(r[f"runs_{p}"]) > 0 and r[f"y_{p}_route"] != ""]
            y = np.array([float(r[f"y_{p}_route"]) for r in rs])
            runs = np.array([float(r[f"runs_{p}"]) for r in rs])
            lat, lng = np.array([float(r["lat"]) for r in rs]), np.array([float(r["lng"]) for r in rs])
            ll = heldout_ll(np.log(runs)[:, None], y, {a: np.array([float(r[f"{c}|route"]) for r in rs])
                                                       for a, c in cols.items()}, lat, lng)
            for i in range(len(rs)):
                recs.append((sp, "", p, lat[i], lng[i], {a: ll[a][i] for a in ll}))
    return recs, group


def pooled(recs, a: str, ref: str, periods=PERIODS, rng_seed=0):
    """(total dLL, species-equal mean dLL per route, n positive / n), each with a 95% bootstrap interval."""
    rs = [r for r in recs if r[2] in periods]
    cells = sorted({f"{np.floor(r[3])}:{np.floor(r[4])}" for r in rs})
    ci = {c: i for i, c in enumerate(cells)}
    sps = sorted({(r[0], r[2]) for r in rs})  # species-period units for the positive count
    spi = {s: i for i, s in enumerate(sorted({r[0] for r in rs}))}
    ui = {s: i for i, s in enumerate(sps)}
    D = np.zeros((len(cells), len(spi)))
    N = np.zeros((len(cells), len(spi)))
    U = np.zeros((len(cells), len(sps)))
    for r in rs:
        d = r[5][a] - r[5][ref]
        D[ci[f"{np.floor(r[3])}:{np.floor(r[4])}"], spi[r[0]]] += d
        N[ci[f"{np.floor(r[3])}:{np.floor(r[4])}"], spi[r[0]]] += 1
        U[ci[f"{np.floor(r[3])}:{np.floor(r[4])}"], ui[(r[0], r[2])]] += d

    def stats(w):
        tot = w @ D.sum(1)
        mean = np.mean((w @ D) / np.maximum(w @ N, 1), axis=-1)
        return tot, mean

    t0, m0 = stats(np.ones(len(cells)))
    pos = int(((np.ones(len(cells)) @ U) > 0).sum())
    rng = np.random.default_rng(rng_seed)
    W = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=B).astype(float)
    tb, mb = stats(W)
    return (t0, np.percentile(tb, [2.5, 97.5])), (m0, np.percentile(mb, [2.5, 97.5])), (pos, len(sps)), len(rs)


def report(recs, comparisons, emit, label=""):
    for per, ps in (("P1+P2", PERIODS), ("P1", ("P1",)), ("P2", ("P2",))):
        emit(f"\n## {label}{per}")
        emit(f"  {'comparison':42s} {'total dLL [95% CI]':>28s}   {'mean dLL/route, species equal [95% CI]':>40s}  dLL>0")
        for a, ref in comparisons:
            (t, tci), (m, mci), (pos, n), nr = pooled(recs, a, ref, ps)
            star = "*" if tci[0] > 0 or tci[1] < 0 else " "
            emit(f"  {a + ' - ' + ref:42s} {t:+9.1f} [{tci[0]:+8.1f}, {tci[1]:+8.1f}]{star}   "
                 f"{m:+9.4f} [{mci[0]:+.4f}, {mci[1]:+.4f}]{'*' if mci[0] > 0 or mci[1] < 0 else ' '}"
                 f"          {pos}/{n}")


def per_species(recs, arms, emit, by_state=False):
    emit(f"\n## per species{' and state' if by_state else ''}: dLL over effort only (check against the run's report)")
    keyf = (lambda r: (r[0], r[1], r[2])) if by_state else (lambda r: (r[0], r[2]))
    acc = defaultdict(lambda: defaultdict(float))
    n = defaultdict(int)
    for r in recs:
        k = keyf(r)
        n[k] += 1
        for a in arms + ["effort only"]:
            acc[k][a] += r[5][a]
    emit("  " + " ".join(f"{x:>8s}" for x in ("unit", "", "routes")) + "".join(f"{a[:24]:>26s}" for a in arms))
    for k in sorted(acc):
        emit(f"  {' '.join(k):24s} {n[k]:5d}" + "".join(f"{acc[k][a] - acc[k]['effort only']:+26.1f}" for a in arms))


def per_species_ci(recs, comparisons, emit):
    """Each species' total dLL for each comparison, P1+P2, with its own 95% cluster-bootstrap interval."""
    emit("\n## per species, P1+P2: total dLL [95% CI], cluster bootstrap over 1-degree cells; * = interval excludes 0")
    emit(f"  {'species':8s} {'routes':>6s}" + "".join(f"{a + ' - ' + ref:>40s}" for a, ref in comparisons))
    by = defaultdict(list)
    for r in recs:
        by[r[0]].append(r)
    for sp in sorted(by):
        cells = []
        for a, ref in comparisons:
            (t, tci), _, _, nr = pooled(by[sp], a, ref)
            star = "*" if tci[0] > 0 or tci[1] < 0 else " "
            cells.append(f"{t:+9.1f} [{tci[0]:+8.1f}, {tci[1]:+8.1f}]{star}")
        emit(f"  {sp:8s} {len(by[sp]):6d}" + "".join(f"{c:>40s}" for c in cells))


def main() -> None:
    mode = sys.argv[1]
    lines: list[str] = []
    out = out_path(f"results_pooled_{mode}.txt")

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)
        out.write_text("\n".join(lines) + "\n")

    if mode == "ecoscape":
        run_out = Path(sys.argv[2])
        recs = load_ecoscape(run_out)
        arms = [a for a in recs[0][5] if a != "effort only"]
        emit(f"# pooled BBS accuracy, {run_out}: {len({r[0] for r in recs})} species, {len(recs)} route-periods; "
             f"cluster bootstrap over 1-degree cells (B = {B}), * = interval excludes 0")
        comps = [(a, "EcoScape") for a in arms if a != "EcoScape"] + \
                [(a, "habitat fraction") for a in arms if a not in ("habitat fraction",)]
        report(recs, comps, emit)
        per_species(recs, arms, emit)
        # ecoscape-new runs have "network default"/"network eBird pick"; the theta sweep has "network t<theta>".
        nets = [a for a in ("network default", "network eBird pick") if a in arms] or \
               [a for a in arms if a.startswith("network")]
        per_species(recs, [a for a in nets + ["EcoScape", "habitat fraction"] if a in arms], emit, by_state=True)
        per_species_ci(recs, [(a, "EcoScape") for a in (nets[:1] if "network default" in arms else nets)] + [("EcoScape", "habitat fraction")], emit)
    elif mode == "layers":
        layers, c_out, table = (Path(a) for a in sys.argv[2:5])
        recs, group = load_layers(layers, c_out, table)
        emit(f"# pooled BBS accuracy, experiment C ({c_out}): {len(group)} species, {len(recs)} route-periods, "
             f"route response; cluster bootstrap over 1-degree cells (B = {B}), * = interval excludes 0")
        comps = [("network", "habitat fraction"), ("network", "habitat amount"), ("habitat amount", "habitat fraction"),
                 ("network default", "habitat fraction"), ("network", "network default")]
        report(recs, comps, emit)
        for g in sorted(set(group.values())):
            report([r for r in recs if group[r[0]] == g], comps[:3], emit, label=f"{g}: ")
        per_species(recs, ["habitat fraction", "habitat amount", "network", "network default"], emit)
        per_species_ci(recs, [("network", "habitat fraction"), ("network default", "habitat fraction")], emit)
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
