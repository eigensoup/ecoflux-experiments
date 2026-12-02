"""EcoScape vs the killed network on new species: the paper's EcoScape modelling, rerun, then ecoflux.

For each species and state:

1. Tiles: EcoScape-style state directories cut from the 50-species layers (``make_state_tiles.py``):
   IUCN habitat in the eBird range, land cover, the Status & Trends-refined transmission table as
   ``transmission_refined_1.csv``, state bounding box plus 100 km, 300 m.
2. EcoScape with the paper's accuracy configuration (``envs/ecoscape/run_ecoscape_paper.py``:
   half-Cauchy dispersal with median d = int(HWI dispersal) pixels truncated at 4d, 1000
   simulations, border 4d); output ``Output/<ECOSCAPE_DIR>/repopulation.tif``, as in the archive.
3. The killed network on the same rasters:
   * ``network default``: theta = 1 and length d, the same table and habitat as EcoScape, no
     tuning (the head-to-head);
   * ``network eBird pick``: experiment C's frozen (table, theta, d), selected on BBS 2000-2011,
     before both test periods; ``habitat amount`` at C's frozen habitat-amount d.
4. Scoring with ``exp_bbs_compare.evaluate`` unchanged: BBS routes in the states, P1 = 2012-2018
   and P2 = 2019-2025, held-out NB log-likelihood, D2, rho, AUC, 2000-resample block bootstrap of
   each arm's difference from EcoScape and from habitat fraction.

With ``TRUNC_K`` set (e.g. ``20,40,80``), both network arms are also solved with CG stopped after
k iterations (``network default k20`` ...), and the iterations of the production solve (rtol 1e-5)
are logged, giving accuracy against cost in CG iterations; results go to
``results_ecoscape_trunc_<sp>.txt``.

Runs are resumable: tiles and EcoScape rasters already on disk are reused. Timings are recorded
for information only; these runs are at background priority and are not speed measurements.

Usage: ``exp_ecoscape_newspecies.py <layers dir> <tiles root> <bbs dir> <tiger shp> <species.csv>
<experiment C out dir> <species>:<ST+ST+...>``.
"""

import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

import exp_bbs_compare as C
from ecoqs.arm_b import load_state
from ecoqs.bbs import load_routes, runs, stop_counts
from ecoqs.out import out_path, progress
from ecoqs.validation import ECOSCAPE_DIR
import torch

from ecoqs.solvers import StencilOperator, conjugate_gradient
from exp_bbs import visits, window_mean
from exp_bbs_compare import read

REPO = Path(__file__).resolve().parents[1]
ENV = REPO / "envs" / "ecoscape"
C.SINGLE = ("habitat fraction", "habitat amount", "network default", "network eBird pick", "EcoScape")
C.PAIRS = {"network pick + ha": ("network eBird pick", "habitat amount"),
           "EcoScape + ha": ("EcoScape", "habitat amount")}
C.SUMMARY = ("habitat fraction", "network default", "network eBird pick", "network pick + ha", "EcoScape",
             "EcoScape + ha")
# Variants of the network solve: ("k20", 20, None) stops CG after 20 iterations, ("r1e-3", None, 1e-3) at rtol 1e-3.
KS = [(f"k{k}", int(k), None) for k in os.environ.get("TRUNC_K", "").split(",") if k] + \
     [(f"r{r}", None, float(r)) for r in os.environ.get("TRUNC_RTOL", "").split(",") if r]
SEED = os.environ.get("ECOSCAPE_SEED")  # rerun EcoScape with this seed into Output/<ECOSCAPE_DIR>_seed<SEED>
ES_DIR = ECOSCAPE_DIR + (f"_seed{SEED}" if SEED else "")
# THETA_SWEEP (e.g. "0.25,1,4,16"): the default network (EcoScape's table and d) at each theta, against EcoScape,
# testing whether accuracy moves towards EcoScape's as theta grows (the best-path limit, prop:theta-limit), and the
# Spearman correlation with EcoScape's map at the route stops.
THETAS = [float(t) for t in os.environ.get("THETA_SWEEP", "").split(",") if t]
TAG = ("theta" if THETAS else "trunc" if os.environ.get("TRUNC_K") else "rtol" if KS else f"seed{SEED}" if SEED
       else "new")
if KS:
    C.SINGLE = ("habitat fraction", "EcoScape", "network default", "network eBird pick",
                *(f"network {a} {v[0]}" for a in ("default", "eBird pick") for v in KS))
    C.PAIRS = {}
    C.SUMMARY = C.SINGLE
if THETAS:
    C.SINGLE = ("habitat fraction", "EcoScape", *(f"network t{t:g}" for t in THETAS))
    C.PAIRS = {}
    C.SUMMARY = C.SINGLE


def visits_k(p: np.ndarray, habitat: np.ndarray, d: float, k: int | None,
             rtol: float = 1e-5) -> tuple[np.ndarray, int]:
    """``visits`` with CG stopped after k iterations, else at ``rtol`` (production 1e-5); iterations."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "mps" else torch.float64
    op = StencilOperator(p, 1.5 / d**2, device=device, dtype=dtype)
    phi, it = conjugate_gradient(op, habitat, rtol=rtol) if k is None else \
        conjugate_gradient(op, habitat, rtol=0.0, max_iter=k)
    return p * phi, it


def frozen_pick(c_out: Path, sp: str) -> tuple[str, float, float, float]:
    """(table, theta, d, habitat-amount d) frozen by experiment C on BBS 2000-2011."""
    text = next(c_out.glob(f"results_layers_{sp}*.txt")).read_text()
    m = re.search(r"frozen: network net (\w+) t([\d.]+) d([\d.]+), habitat amount ha d([\d.]+)", text)
    return m[1], float(m[2]), float(m[3]), float(m[4])


def permeability(sd: Path, table: str, theta: float, habitat: np.ndarray) -> np.ndarray:
    """As ``ecoqs.arm_b.load_state``, with a chosen transmission table."""
    lut = np.zeros(65536)
    with (sd / table).open() as f:
        for r in csv.DictReader(f):
            lut[int(r["map_code"])] = float(r["transmission"])
    with rasterio.open(sd / "terrain.tif") as src:  # raw codes (0 = nodata maps to 0)
        terrain = src.read(1)
    p = lut[terrain] ** theta
    p[habitat > 0] = 1.0
    return p


def ecoscape(sd: Path, d: int, emit) -> None:
    out = sd / "Output" / ES_DIR / "repopulation.tif"
    if out.exists():
        emit(f"    EcoScape: reusing {out.relative_to(sd.parent.parent)}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.tif")
    cmd = [ENV / ".venv/bin/python", "-u", ENV / "run_ecoscape_paper.py", sd / "habitat.tif", sd / "terrain.tif",
           sd / "transmission_refined_1.csv", d, "mps", tmp] + ([SEED] if SEED else [])
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError(f"EcoScape failed on {sd}: {res.stderr[-2000:]}")
    tmp.rename(out)
    emit(f"    EcoScape (paper configuration, d {d}): {res.stdout.strip().splitlines()[-1]}")


def write_routes(path: Path, rows) -> None:
    """Per-route table for pooling (``pool_bbs.py``): counts and covariates over the stops valid in every arm,
    as ``exp_bbs_compare.evaluate`` uses them (it also requires >= 40 valid stops and habitat on some stop)."""
    with path.open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["route", "state", "lat", "lng", "n_valid", "hab_max"] + [f"runs_{p}" for p in C.PERIODS]
                    + [f"y_{p}" for p in C.PERIODS] + list(C.SINGLE))
        for r, st, nruns, tot, per in rows:
            valid = np.all([~np.isnan(v) for v in per.values()], axis=0)
            if not valid.any():
                continue
            wr.writerow([r.rteno, st, r.lat, r.lng, int(valid.sum()), float(np.max(per["habitat fraction"][valid]))]
                        + [nruns.get(p, "") for p in C.PERIODS]
                        + [float(tot[p][valid].sum()) if p in tot else "" for p in C.PERIODS]
                        + [float(np.mean(per[n][valid])) for n in C.SINGLE])


def main() -> None:
    layers, tiles, bbs, tiger, table, c_out = (Path(a).expanduser() for a in sys.argv[1:7])
    sp, states = sys.argv[7].split(":")
    states = states.split("+")
    row = {r["key"]: r for r in csv.DictReader(table.open())}[sp]
    d = int(float(row["dispersal_px"]))  # the archive's int() of the HWI dispersal
    tab, th, d_pick, d_ha = frozen_pick(c_out, sp)
    lines: list[str] = []
    out = out_path(f"results_ecoscape_{TAG}_{sp}.txt")

    def emit(s: str) -> None:
        print(s, flush=True)
        lines.append(s)
        out.write_text("\n".join(lines) + "\n")

    t0 = time.time()
    emit(f"# {sp}: {row['common']}; EcoScape paper configuration vs killed network on BBS routes in "
         f"{', '.join(states)}; d {d} px; frozen pick (experiment C, BBS 2000-2011): {tab} theta {th:g} d {d_pick:g}, "
         f"habitat amount d {d_ha:g}")
    missing = [s for s in states if not (tiles / sp / f"US-{s}" / "tile.json").exists()]
    if missing:
        subprocess.run([sys.executable, str(REPO / "scripts" / "make_state_tiles.py"), str(layers), str(tiger),
                        str(tiles), sp, ",".join(missing)], check=True)

    rr = {p: runs(bbs, yrs) for p, yrs in C.PERIODS.items()}
    ids = {i for r in rr.values() for v in r.values() for i in v}
    counts = stop_counts(bbs, int(row["aou"]), ids)
    routes = [r for r in load_routes(bbs, tiger) if r.state[3:] in states and any(r.rteno in rr[p] for p in rr)]
    rows = []
    for st in states:
        sd = tiles / sp / f"US-{st}"
        mine = [r for r in routes if r.state == f"US-{st}"]
        emit(f"  US-{st}: {len(mine)} routes")
        if not mine:
            continue
        ts = time.time()
        ecoscape(sd, d, emit)
        te = time.time()
        p1, habitat, aff, crs = load_state(sd, 1.0)
        p_pick = permeability(sd, "transmission_refined_1.csv" if tab == "st" else "transmission_iucn.csv", th, habitat)
        if THETAS:
            surf = {}
            for t in THETAS:
                pt, *_ = load_state(sd, t)
                surf[f"network t{t:g}"] = visits(pt, habitat, float(d))
                del pt
        elif KS:
            surf, its = {}, {}
            for name, pp, dd in (("default", p1, float(d)), ("eBird pick", p_pick, d_pick)):
                ref, its[name] = visits_k(pp, habitat, dd, None)
                surf[f"network {name}"] = ref
                h = habitat > 0
                parts = []
                for tag, k, r in KS:
                    v, it = visits_k(pp, habitat, dd, k, r if r else 1e-5)
                    surf[f"network {name} {tag}"] = v
                    err = float(np.linalg.norm(v[h] - ref[h]) / np.linalg.norm(ref[h]))
                    parts.append(f"{tag}: {it} it, field error {err:.4f}")
                emit(f"    {name}: production {its[name]} it; " + "; ".join(parts))
        else:
            surf = {"network default": visits(p1, habitat, float(d)),
                    "network eBird pick": visits(p_pick, habitat, d_pick)}
        if not THETAS:
            surf["habitat amount"] = visits(np.ones_like(p1), habitat, d_ha)
        surf["habitat fraction"] = habitat.astype(float)
        a, aff_e, _ = read(sd / "Output" / ES_DIR / "repopulation.tif")
        emit(f"    killed network: {len(surf) - 2} solves in {time.time() - te:.0f} s (EcoScape step {te - ts:.0f} s)")
        for r in mine:
            ok = ~np.isnan(r.stops[:, 0])
            xs, ys = transform("EPSG:4326", crs, list(r.stops[ok, 0]), list(r.stops[ok, 1]))
            per = {}
            for name in C.SINGLE:
                v = np.full(50, np.nan)
                v[ok] = window_mean(a, aff_e, xs, ys) if name == "EcoScape" else window_mean(surf[name], aff, xs, ys)
                per[name] = v
            tot = {p: np.sum([counts.get(i, np.zeros(50)) for i in rr[p][r.rteno]], axis=0)
                   for p in rr if r.rteno in rr[p]}
            rows.append((r, f"US-{st}", {p: len(rr[p][r.rteno]) for p in tot}, tot, per))
        del surf, p1, p_pick, habitat, a

    write_routes(out_path(f"routes_ecoscape_{TAG}_{sp}.csv"), rows)
    if THETAS:
        from scipy.stats import spearmanr
        emit("\n  Spearman correlation with EcoScape at route stops (all states):")
        es = np.concatenate([r[4]["EcoScape"] for r in rows])
        for t in THETAS:
            v = np.concatenate([r[4][f"network t{t:g}"] for r in rows])
            ok = np.isfinite(es) & np.isfinite(v)
            emit(f"    theta {t:6g}: rho {spearmanr(es[ok], v[ok]).statistic:.4f} ({int(ok.sum())} stops)")
    summary: list = []
    for p in C.PERIODS:
        try:
            C.evaluate(rows, p, emit, summary, sp)
        except Exception as e:
            emit(f"  {p}: FAILED {type(e).__name__}: {e}")
    emit("\n# summary: species period routes arm dLL D2 rho AUC [dLL - EcoScape 95% CI] [D2 - habitat fraction 95% CI]")
    for s_, p, n, arm, g, d2, rho, auc, ci, ci2 in summary:
        c = "" if ci is None else f"[{ci[0]:+7.1f}, {ci[1]:+7.1f}]"
        c2 = "" if ci2 is None else f"[{ci2[0]:+.3f}, {ci2[1]:+.3f}]"
        emit(f"{s_:8s} {p:4s} {n:5d} {arm:20s} {g:+8.1f} {d2:6.3f} {rho:6.3f} {auc:6.3f}  {c:>20s}  {c2:>18s}")
    emit(f"\n{sp} done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
    progress(1, 1, "done")
