"""Killed network against EcoScape and Omniscape on BBS routes, with defensible metrics.

Usage: ``uv run python -u exp_bbs_compare.py <data dir> <derived dir> <bbs dir> [species,...]``,
``<data dir>`` holding ``US-Conform`` and ``terrain_inputs``. Output: results_compare_<species>.txt
and results_compare_summary.txt (appended per species).

Design (fixed before looking at BBS):

* Nothing is tuned on BBS. The killed network uses the eBird-frozen ``(theta, d)``
  (``exp_bbs.FROZEN``) and the published radius for the default; EcoScape and Omniscape are the
  published per-state rasters (EcoScape: repopulation of the half-Cauchy run, and its flow
  ``gradient``; Omniscape: ``cum_currmap``).
* Paired: every arm is scored on the same routes, folds, effort terms (log runs, log valid stops)
  and transform (``logged``). Routes need >= 40 stops valid in every arm and habitat on some stop.
* Covariate per route: mean over stops of the 3 x 3-pixel mean around each stop (the support of an
  eBird cell), on the arm's own raster. Network arms are per-state solves (the same domains as
  EcoScape and Omniscape), plus the continental pick (``exp_continent``) as a no-state-edge variant.
* Baselines: effort only, and habitat fraction (no connectivity at all).
* Periods: P1 = 2012-2018 (the eBird window) and P2 = 2019-2025 (later in time).
* Metrics, all on out-of-fold predictions (10 spatial-block folds of 1-degree cells), with
  leave-one-state-out log-likelihood as a second scheme:
  - ``dLL``: held-out NB log-likelihood gain over effort only (sum over routes; per route in brackets);
  - ``D2``: deviance explained (count R^2; 0 = constant prediction);
  - ``rho``: Spearman correlation of predicted and observed birds per run;
  - ``AUC``: detection AUROC.
* Uncertainty: cluster bootstrap over 1-degree blocks (``B`` resamples) of each arm's difference
  from EcoScape, with predictions held fixed (sampling variability of the test routes, not of the
  fits). A 95% interval excluding 0 is reported as such.
"""

import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

from ecoqs.out import out_path, progress
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.metrics import heldout_predictions, row_metrics
from ecoqs.validation import ECOSCAPE_DIR
from exp_ab_nested import logged
from exp_bbs import AOU, blocks, state_surfaces, window_mean
from exp_continent import gains

PERIODS = {"P1": (2012, 2018), "P2": (2019, 2025)}
B = 2000
FLOW_DIR = "Cv4-Flow_distance:1_scale_permeability:1_cauchy:True_permeability:True_num_simulations:1000"
REF = "EcoScape"
REF2 = "habitat fraction"  # second reference: does connectivity beat no connectivity?
SINGLE = ("habitat fraction", "habitat amount", "network default", "network eBird pick", "network continental",
          "EcoScape", "EcoScape flow", "Omniscape")
PAIRS = {"network pick + ha": ("network eBird pick", "habitat amount"),
         "EcoScape + ha": ("EcoScape", "habitat amount"),
         "Omniscape + ha": ("Omniscape", "habitat amount")}
SUMMARY = ("habitat fraction", "network eBird pick", "network pick + ha", "EcoScape", "Omniscape", "Omniscape + ha")


def read(path: Path):
    with rasterio.open(path) as s:
        a = s.read(1).astype(float)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        return a, s.transform, s.crs


def route_surfaces(species, data, derived, bbs, tiger, emit, t0):
    sp_dir = data / "US-Conform" / species
    states = sorted(p.name[3:] for p in sp_dir.glob("US-*")
                    if (p / "Output" / ECOSCAPE_DIR / "observations.csv").exists())
    rr = {p: runs(bbs, yrs) for p, yrs in PERIODS.items()}
    ids = {i for r in rr.values() for v in r.values() for i in v}
    counts = stop_counts(bbs, AOU[species], ids)
    routes = [r for r in load_routes(bbs, tiger) if r.state[3:] in states and any(r.rteno in rr[p] for p in rr)]
    cont = {n: read(derived / species / "continent" / f"{n}.tif") for n in ("pick",)}
    rows = []
    for st in states:
        mine = [r for r in routes if r.state == f"US-{st}"]
        if not mine:
            continue
        sd = sp_dir / f"US-{st}"
        surf, habitat, aff_s, crs_s = state_surfaces(sd, species)
        a, aff, _ = read(sd / "Output" / FLOW_DIR / "gradient.tif")
        surf["EcoScape flow"] = (a, aff)
        a, aff, _ = read(data / "US-Conform" / "Omniscape" / "output" / f"{species}_US-{st}" / "cum_currmap.tif")
        surf["Omniscape"] = (a, aff)
        surf["habitat fraction"] = (habitat.astype(float), aff_s)
        for r in mine:
            ok = ~np.isnan(r.stops[:, 0])
            xs, ys = transform("EPSG:4326", crs_s, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            per = {}
            for name in SINGLE:
                v = np.full(50, np.nan)
                if name == "network continental":
                    arr, aff, crs = cont["pick"]
                    xg, yg = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
                    v[ok] = window_mean(arr, aff, xg, yg)
                else:
                    arr, aff = surf[name]
                    v[ok] = window_mean(arr, aff, xs, ys)
                per[name] = v
            tot = {p: np.sum([counts.get(i, np.zeros(50)) for i in rr[p][r.rteno]], axis=0)
                   for p in rr if r.rteno in rr[p]}
            rows.append((r, f"US-{st}", {p: len(rr[p][r.rteno]) for p in tot}, tot, per))
        emit(f"  US-{st}: {len(mine)} routes, {time.time() - t0:.0f} s")
    return rows


def evaluate(rows, period, emit, summary, species):
    keep = []
    for r, st, nruns, tot, per in rows:
        if period not in tot:
            continue
        valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
        if valid.sum() >= 40 and np.nanmax(per["habitat fraction"][valid]) > 0:
            keep.append((r, st, nruns[period], tot[period], per, valid))
    y = np.array([k[3][k[5]].sum() for k in keep])
    runs_n = np.array([k[2] for k in keep], float)
    effort = np.column_stack([np.log(runs_n), np.log([k[5].sum() for k in keep])])
    lat, lng = np.array([k[0].lat for k in keep]), np.array([k[0].lng for k in keep])
    lab = blocks(lat, lng)
    cell = np.array([f"{np.floor(a)}:{np.floor(b)}" for a, b in zip(lat, lng)])

    def cov(name):
        return logged(np.array([np.nanmean(k[4][name][k[5]]) for k in keep]))

    c = {n: cov(n) for n in SINGLE}
    arms = {n: c[n][:, None] for n in SINGLE}
    arms.update({n: np.column_stack([c[a], c[b]]) for n, (a, b) in PAIRS.items()})
    emit(f"\n## {species} {period} {PERIODS[period]}: {len(keep)} routes, detections on {int((y > 0).sum())}, "
         f"{int(y.sum())} birds, {len(set(cell))} 1-degree blocks")

    pred = {"effort only": heldout_predictions(effort, y, None, lab)}
    for n, x in arms.items():
        pred[n] = heldout_predictions(effort, y, x, lab)
    met = {n: row_metrics(y, *p, runs_n) for n, p in pred.items()}
    base_ll = met["effort only"]["LL"]
    st_lab = np.array([k[1] for k in keep])
    lso = gains(y, effort, arms, st_lab) if len(set(st_lab)) >= 3 else {}

    # Cluster bootstrap of differences from the reference arm.
    rng = np.random.default_rng(0)
    uc = np.unique(cell)
    members = {u: np.flatnonzero(cell == u) for u in uc}
    diffs = {n: [] for n in arms if n != REF}
    diffs2 = {n: [] for n in arms if n != REF2}
    for _ in range(B):
        idx = np.concatenate([members[u] for u in rng.choice(uc, len(uc))])
        m = {n: row_metrics(y, *pred[n], runs_n, idx) for n in arms}
        for n in diffs:
            diffs[n].append([m[n][k] - m[REF][k] for k in ("LL", "D2", "rho", "AUC")])
        for n in diffs2:
            diffs2[n].append([m[n][k] - m[REF2][k] for k in ("LL", "D2", "rho", "AUC")])
    ci = {n: np.percentile(np.array(v), [2.5, 97.5], axis=0) for n, v in diffs.items()}
    ci2 = {n: np.percentile(np.array(v), [2.5, 97.5], axis=0) for n, v in diffs2.items()}

    def star(lo, hi):
        return "*" if lo > 0 or hi < 0 else " "

    emit(f"  effort only: D2 {met['effort only']['D2']:.3f}  rho {met['effort only']['rho']:.3f}  "
         f"AUC {met['effort only']['AUC']:.3f}")
    emit(f"  {'arm':22s} {'dLL (per route)':>18s} {'LOSO dLL':>9s} {'D2':>6s} {'rho':>6s} {'AUC':>6s}   "
         f"difference from {REF}, 95% block-bootstrap CI (* excludes 0): dLL | D2 | AUC")
    for n in sorted(arms, key=lambda a: -met[a]["LL"]):
        m = met[n]
        g = m["LL"] - base_ll
        lo_s = f"{lso[n][0]:+9.1f}" if n in lso else f"{'.':>9s}"
        line = (f"  {n:22s} {g:+9.1f} ({g / len(y):+.3f}) {lo_s} {m['D2']:6.3f} {m['rho']:6.3f} {m['AUC']:6.3f}   ")
        if n == REF:
            line += "(reference)"
        else:
            lo, hi = ci[n]
            d = [m[k] - met[REF][k] for k in ("LL", "D2", "rho", "AUC")]
            line += (f"{d[0]:+7.1f} [{lo[0]:+6.1f},{hi[0]:+6.1f}]{star(lo[0], hi[0])} | "
                     f"{d[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]{star(lo[1], hi[1])} | "
                     f"{d[3]:+.3f} [{lo[3]:+.3f},{hi[3]:+.3f}]{star(lo[3], hi[3])}")
        if n != REF2:
            lo, hi = ci2[n]
            d = [m[k] - met[REF2][k] for k in ("LL", "D2", "rho", "AUC")]
            line += (f"   || vs {REF2}: {d[0]:+7.1f} [{lo[0]:+6.1f},{hi[0]:+6.1f}]{star(lo[0], hi[0])} | "
                     f"{d[1]:+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]{star(lo[1], hi[1])}")
        emit(line)
    for n in (x for x in SUMMARY if x in met):
        summary.append((species, period, len(y), n, met[n]["LL"] - base_ll, met[n]["D2"], met[n]["rho"], met[n]["AUC"],
                        None if n == REF else ci[n][:, 0], None if n == REF2 else ci2[n][:, 1]))


def main() -> None:
    data, derived, bbs = (Path(a).expanduser() for a in sys.argv[1:4])
    species_list = sys.argv[4].split(",") if len(sys.argv) > 4 else ["acowoo", "stejay", "pilwoo"]
    tiger = data / "terrain_inputs" / "tl_2023_us_state" / "tl_2023_us_state.shp"
    summary: list = []
    for i, sp in enumerate(species_list):
        progress(i, len(species_list), sp)
        lines: list[str] = []
        out = out_path(f"results_compare_{sp}.txt")

        def emit(s: str) -> None:
            print(s, flush=True)
            lines.append(s)
            out.write_text("\n".join(lines) + "\n")

        t0 = time.time()
        emit(f"# {sp}: killed network vs EcoScape vs Omniscape on BBS routes (configurations frozen before BBS)")
        rows = route_surfaces(sp, data, derived, bbs, tiger, emit, t0)
        for p in PERIODS:
            try:
                evaluate(rows, p, emit, summary, sp)
            except Exception as e:
                emit(f"  {p}: FAILED {type(e).__name__}: {e}")
        emit(f"\n{sp} done, {time.time() - t0:.0f} s")

    out = ["# BBS routes, frozen configurations: held-out gain over effort (dLL), deviance explained (D2),",
           "# Spearman rho per run, detection AUROC; [lo, hi] = 95% block-bootstrap CIs of dLL minus EcoScape's",
           "# and of D2 minus habitat fraction's (no connectivity)", "",
           f"{'species':8s} {'period':6s} {'routes':>6s} {'arm':22s} {'dLL':>8s} {'D2':>6s} {'rho':>6s} {'AUC':>6s}  "
           f"{'dLL - EcoScape, 95% CI':>24s}  {'D2 - habitat, 95% CI':>18s}"]
    for sp, p, n, arm, g, d2, rho, auc, ci, ci2 in summary:
        c = "" if ci is None else f"[{ci[0]:+7.1f}, {ci[1]:+7.1f}]"
        c2 = "" if ci2 is None else f"[{ci2[0]:+.3f}, {ci2[1]:+.3f}]"
        out.append(f"{sp:8s} {p:6s} {n:6d} {arm:22s} {g:+8.1f} {d2:6.3f} {rho:6.3f} {auc:6.3f}  {c:>24s}  {c2:>18s}")
    text = "\n".join(out) + "\n"
    out_path("results_compare_summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
    progress(1, 1, "done")
