"""BBS scale sweep, temporal transfer and population change, on the cached continental rasters.

Usage: ``uv run python -u exp_bbs_periods.py <derived dir> <bbs dir> <species>``.
Output: results_periods_<species>.txt. CPU only, no solves: it reads
``<derived>/<species>/continent/{habitat,pick,ha}.tif`` written by ``exp_continent.py``.

Covariates are disc means of the continental network pick (``pick``) and habitat amount (``ha``)
around each route's published start point (US and Canadian routes), as in ``exp_continent``.
Responses: stops 1-5 (``start``) or all 50 stops (``route``), summed over acceptable runs.
Periods: P1 = 2012-2018 (the eBird window; the frozen picks came from it), P2 = 2019-2025.

1. Scale sweep (P1, spatial blocks): disc radius in ``RADII`` km for both responses. Which
   spatial support of the connectivity surface predicts counts best?
2. Temporal transfer: on routes run in both periods, fit on P1 rows of the training blocks and
   score P2 rows of the held-out block; compared with fitting on P2 rows of the training blocks
   (same-period). The gap is what the model loses from 2012-2018 to 2019-2025.
3. Population change: P2 counts with effort ``log runs`` plus prior abundance
   ``log(1 + P1 count per run)``; does connectivity predict P2 abundance beyond P1 abundance?
"""

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

from ecoqs.out import out_path
from ecoqs.bbs import load_starts, runs, stop_counts
from exp_ab_nested import logged
from exp_ab_select import score
from exp_bbs import AOU, blocks
from exp_continent import gains
from exp_continental import disc_mean

P1, P2 = (2012, 2018), (2019, 2025)
RADII = (1.0, 2.0, 3.5, 5.0, 10.0, 20.0, 40.0)
START_KM, ROUTE_KM = 3.5, 20.0
STOPS = {"start": slice(0, 5), "route": slice(0, 50)}
COUNTRIES = ("840", "124")


def arms(dp, dh):
    return {"pick": logged(dp)[:, None], "ha": logged(dh)[:, None],
            "pick + ha": np.column_stack([logged(dp), logged(dh)])}


def main() -> None:
    derived, bbs = (Path(a).expanduser() for a in sys.argv[1:3])
    species = sys.argv[3]
    t0 = time.time()
    lines: list[str] = []
    out = out_path(f"results_periods_{species}.txt")

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)
        out.write_text("\n".join(lines) + "\n")

    def safe(label, f):
        try:
            return f()
        except Exception as e:  # one failed fit should not lose the rest of the run
            emit(f"  {label}: FAILED {type(e).__name__}: {e}")
            return None

    def show(label, res):
        if res is None:
            return
        emit(f"  {label}")
        for arm in sorted(res, key=lambda a: -res[a][0]):
            g, b, n = res[arm]
            emit(f"    {arm:10s} {g:+8.1f}   beats effort {b}/{n}")

    odir = derived / species / "continent"
    rast = {}
    for n in ("habitat", "pick", "ha"):
        with rasterio.open(odir / f"{n}.tif") as src:
            rast[n] = src.read(1)
            aff, crs = src.transform, src.crs
    emit(f"# {species}: continental rasters {rast['pick'].shape}, loaded {time.time() - t0:.0f} s")

    starts = load_starts(bbs, COUNTRIES)
    r1, r2 = runs(bbs, P1, COUNTRIES), runs(bbs, P2, COUNTRIES)
    ids = {i for r in (r1, r2) for v in r.values() for i in v}
    counts = stop_counts(bbs, AOU[species], ids)
    emit(f"  BBS: {len(r1)} routes run in {P1}, {len(r2)} in {P2}; counts read {time.time() - t0:.0f} s")

    keys = [k for k in starts if k in r1 or k in r2]
    xs, ys = transform("EPSG:4326", crs, [starts[k][2] for k in keys], [starts[k][3] for k in keys])
    disc = {}
    for k, x, y in zip(keys, xs, ys):
        disc[k] = {(n, r): disc_mean(rast[n], aff, x, y, r * 1000.0 / abs(aff.a))
                   for n in ("pick", "ha", "habitat") for r in RADII}
    keys = [k for k in keys if np.isfinite(disc[k][("habitat", ROUTE_KM)]) and disc[k][("habitat", ROUTE_KM)] > 0]
    del rast
    emit(f"  {len(keys)} routes with habitat within {ROUTE_KM:g} km of the start; discs {time.time() - t0:.0f} s")

    def total(k, rr, s):
        return float(np.sum([counts.get(i, np.zeros(50))[STOPS[s]].sum() for i in rr[k]]))

    def cov(ks, r):
        return (np.array([disc[k][("pick", r)] for k in ks]), np.array([disc[k][("ha", r)] for k in ks]))

    def latlng(ks):
        return np.array([starts[k][3] for k in ks]), np.array([starts[k][2] for k in ks])

    # 1. Scale sweep on P1.
    k1 = [k for k in keys if k in r1]
    lab1 = blocks(*latlng(k1))
    eff1 = np.array([[np.log(len(r1[k]))] for k in k1])
    emit(f"\n## 1. Scale sweep, {P1}, {len(k1)} routes, spatial blocks; gain over effort only")
    for s in STOPS:
        y = np.array([total(k, r1, s) for k in k1])
        emit(f" response {s}: detections on {int((y > 0).sum())} routes")
        for r in RADII:
            show(f"{s}, radius {r:g} km", safe(f"{s} r{r:g}", lambda: gains(y, eff1, arms(*cov(k1, r)), lab1)))
    emit(f"  sweep done {time.time() - t0:.0f} s")

    # 2. Temporal transfer and 3. population change, on routes run in both periods.
    kb = [k for k in keys if k in r1 and k in r2]
    lab = blocks(*latlng(kb))
    n = len(kb)
    emit(f"\n## 2-3. {len(kb)} routes run in both {P1} and {P2}")
    for s, rad in (("start", START_KM), ("route", ROUTE_KM)):
        y1 = np.array([total(k, r1, s) for k in kb])
        y2 = np.array([total(k, r2, s) for k in kb])
        n1 = np.array([len(r1[k]) for k in kb], float)
        n2 = np.array([len(r2[k]) for k in kb], float)
        emit(f" response {s}, radius {rad:g} km: detections on {int((y1 > 0).sum())} routes in P1, "
             f"{int((y2 > 0).sum())} in P2; count per run P1 {y1.sum() / n1.sum():.3f}, P2 {y2.sum() / n2.sum():.3f}")
        if (y2 > 0).sum() < 10:
            emit("  too few detections, skipped")
            continue
        a = arms(*cov(kb, rad))
        # Stacked rows: first n are P1, next n are P2.
        y = np.concatenate([y1, y2])
        eff = np.log(np.concatenate([n1, n2]))[:, None]
        per = np.concatenate([np.zeros(n, bool), np.ones(n, bool)])
        fold = np.concatenate([lab, lab])

        def transfer(train_period):
            res = {}
            for name, x in [("effort only", None)] + list(a.items()):
                xx = None if x is None else np.vstack([x, x])
                tot = 0.0
                for f in np.unique(lab):
                    tr = (fold != f) & (per == train_period)
                    te = (fold == f) & per
                    tot += score(eff, y, xx, tr, te)[0]
                res[name] = tot
            return res

        for tp, label in ((False, f"fit {P1} -> score {P2}"), (True, f"fit {P2} -> score {P2} (same period)")):
            res = safe(label, lambda: transfer(tp))
            if res is not None:
                emit(f"  [{s}] {label}: held-out P2 log-lik gain over effort only")
                for name in a:
                    emit(f"    {name:10s} {res[name] - res['effort only']:+8.1f}")
        prior = np.column_stack([np.log(n2), np.log1p(y1 / n1)])
        show(f"[{s}] population change: P2 counts, effort + P1 abundance, spatial blocks; gain over that",
             safe("change", lambda: gains(y2, prior, a, lab)))
    emit(f"\n{species} done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
