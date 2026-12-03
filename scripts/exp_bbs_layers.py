"""Experiment C: BBS accuracy on the 50-species layers (``envs/ecoscape/make_layers.py``).

Usage: ``uv run python -u exp_bbs_layers.py <layers dir> <bbs dir> <species.csv> <species,...>``.
Output: results_layers_<species>.txt and, for reanalysis without solves,
``<layers dir>/<species>/bbs_cov.csv`` (per-route covariates, runs and counts).

Differences from ``exp_bbs_newspecies.py`` (which used forest land cover, a fixed eastern region and
P0-detection ranges for every species):

* Grid, habitat and permeability are each species' own layers: ``landcover.tif`` (Albers 300 m,
  range + 100 km), ``habitat.tif`` (IUCN classes plus abundance-added classes), and the two
  transmission tables ``transmission_iucn.csv`` (EcoScape's (1 - r)^0.3) and ``transmission_st.csv``
  (refined with Status & Trends abundance).
* Routes: US routes whose start lies in the breeding (else resident) S&T range and has habitat within
  ``ROUTE_KM``.

Candidates (each one CG solve over the grid; only disc means at route starts are kept):

* network: theta in ``THETAS`` x d in ``DS`` plus the AVONET dispersal d, for both tables;
* habitat amount: theta = 0 at each d.

Protocol, as in ``exp_bbs_newspecies.py``:

1. P0 (2000-2011): spatial-block CV gain over effort only (route response); freeze the best network
   (over both tables) and the best habitat amount.
2. P1 (2012-2018) and P2 (2019-2025): held-out gains and D2/AUC of habitat fraction, habitat amount,
   the frozen network, network + habitat amount, and the unselected default network (IUCN table,
   theta 1, AVONET d), for the route and start responses.

Options (environment):

* ``SOLVER=cli`` solves with the ``ecoflux solve`` CLI (Rust, tiled Metal/CPU) instead of the PyTorch
  MPS solver, which runs out of GPU memory on the 300 m grids. Same model, same rtol (1e-5).
* ``TAG`` is appended to the output suffix (e.g. ``wide``: ``results_layers_<sp>_600m_wide.txt`` and
  ``bbs_cov_600m_wide.csv``), so a run with another grid never overwrites the covariates of experiment C.
* ``REUSE`` names a suffix (e.g. ``_600m``) whose ``bbs_cov<REUSE>.csv`` supplies the disc means of
  candidates already solved there; only candidates missing from it are solved.

A species that fails exits the script with status 1 after the remaining species, so the runner records
the step as failed.
"""

import csv
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.wkb
from affine import Affine
from rasterio.warp import transform

from ecoqs.bbs import load_starts, runs, stop_counts
from ecoqs.metrics import metrics
from ecoqs.out import out_path, progress
from exp_ab_nested import logged
from exp_bbs import blocks, visits
from exp_continent import gains
from exp_continental import disc_mean

P0, P1, P2 = (2000, 2011), (2012, 2018), (2019, 2025)
THETAS = tuple(float(v) for v in os.environ.get("THETAS", "0.25,0.5,1,2,4").split(","))
DS = tuple(float(v) for v in os.environ.get("DS", "2.625,5.5,11.25,22.5,45").split(","))
TABLES = ("iucn", "st")
# COARSEN = f > 1 solves on f x f blocks (f = 2: 600 m). Land cover: top-left pixel of each block
# (nearest); habitat: block fraction, source where >= 0.5. d stays in 300 m pixels in labels and is
# divided by f for the solve. Output files get the suffix _<300 f>m.
COARSEN = int(os.environ.get("COARSEN", "1"))
SUFFIX = ("" if COARSEN == 1 else f"_{300 * COARSEN}m") + (f"_{os.environ['TAG']}" if os.environ.get("TAG") else "")
SOLVER = os.environ.get("SOLVER", "torch")
REUSE = os.environ.get("REUSE")
START_KM, ROUTE_KM = 3.5, 20.0
STOPS = {"start": slice(0, 5), "route": slice(0, 50)}
MIN_P0_DETECTIONS = 30


def breeding_range(gpkg: Path) -> shapely.Geometry:
    """Breeding (else resident) feature of a Status & Trends range GeoPackage, EPSG:4326."""
    con = sqlite3.connect(gpkg)
    rows = dict(con.execute("select season, geom from range").fetchall())
    con.close()
    blob = rows.get("breeding") or rows.get("resident")
    if blob is None:
        raise LookupError(f"no breeding or resident range in {gpkg} (seasons {sorted(rows)})")
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 0x07]  # GeoPackage binary header
    return shapely.wkb.loads(bytes(blob[8 + env:]))


def lut(path: Path) -> np.ndarray:
    t = np.zeros(65536, dtype=np.float32)
    with path.open() as f:
        for r in csv.DictReader(f):
            t[int(r["map_code"])] = float(r["transmission"])
    return t


class CliSolver:
    """``ecoflux solve`` on rasters written once per species: habitat, land-cover codes and an all-ones
    permeability (habitat amount). The CLI sets p = table[code]^theta off habitat and p = 1 on it, as
    here; its output is the expected visits p phi."""

    def __init__(self, lc, hab, aff, crs):
        self.tmp = tempfile.TemporaryDirectory(prefix="bbs-layers-")
        self.dir = Path(self.tmp.name)
        prof = dict(driver="GTiff", height=lc.shape[0], width=lc.shape[1], count=1, crs=crs, transform=aff,
                    compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
        for name, a, dt in (("h", hab, "float32"), ("lc", lc, "uint16"), ("ones", np.ones(lc.shape, np.float32), "float32")):
            with rasterio.open(self.dir / f"{name}.tif", "w", dtype=dt, **prof) as dst:
                dst.write(a.astype(dt), 1)
        self.iterations = []

    def __call__(self, ell, table=None, theta=None):
        src = ["--permeability", self.dir / "ones.tif"] if table is None else \
              ["--terrain", self.dir / "lc.tif", "--table", table, "--theta", f"{theta:g}"]
        out = self.dir / "v.tif"
        r = subprocess.run(["ecoflux", "solve", "--habitat", self.dir / "h.tif", *src, "-d", f"{ell:.6g}",
                            "--rtol", "1e-5", "-o", out], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"ecoflux solve failed ({r.returncode}): {r.stderr[-2000:]}")
        with rasterio.open(out) as f:
            v = f.read(1)
        out.unlink()
        return v


def reused(d_dir, keys):
    """Disc means per candidate from ``bbs_cov<REUSE>.csv``, for the routes in ``keys``."""
    if not REUSE:
        return {}
    with (d_dir / f"bbs_cov{REUSE}.csv").open() as fh:
        rows = {int(r["route"]): r for r in csv.DictReader(fh)}
    cols = {c.rsplit("|", 1)[0] for c in next(iter(rows.values())) if "|" in c}
    if missing := [k for k in keys if k not in rows]:
        raise LookupError(f"{len(missing)} routes missing from bbs_cov{REUSE}.csv")
    return {c: {k: {s: float(rows[k][f"{c}|{s}"]) for s in STOPS} for k in keys} for c in cols}


def run_species(row, d_dir, bbs, starts, rr, emit):
    t0 = time.time()
    sp, aou = row["key"], int(row["aou"])
    meta = json.loads((d_dir / "meta.json").read_text())
    with rasterio.open(d_dir / "landcover.tif") as src:
        lc, aff, shape, crs = src.read(1), src.transform, (src.height, src.width), src.crs
    with rasterio.open(d_dir / "habitat.tif") as src:
        hab = src.read(1) > 0
    frac = hab.astype(np.float32)
    if COARSEN > 1:
        f = COARSEN
        H, W = shape[0] // f * f, shape[1] // f * f
        lc = lc[:H:f, :W:f].copy()
        frac = frac[:H, :W].reshape(H // f, f, W // f, f).mean(axis=(1, 3))
        hab = frac >= 0.5
        aff, shape = aff * Affine.scale(f), lc.shape
    d_avonet = float(row["dispersal_px"])
    ds = tuple(sorted(set(DS) | {round(d_avonet, 2)}))
    emit(f"# {sp}: {row['common']} ({row['group']}), AOU {aou}; grid {shape[0]}x{shape[1]} ({aff.a:g} m) = "
         f"{shape[0] * shape[1] / 1e6:.0f}M px, habitat {int(hab.sum())} px; AVONET d {d_avonet:g}; "
         f"refine {meta['refine_method']}, added classes {meta['added_classes'] or 'none'}")
    if not hab.any():
        emit("  no habitat; skipped")
        return

    ids = {i for r in rr.values() for v in r.values() for i in v}
    counts = stop_counts(bbs, aou, ids)

    def total(k, period, s):
        return float(np.sum([counts.get(i, np.zeros(50))[STOPS[s]].sum() for i in rr[period][k]]))

    # Routes: start in the breeding range, inside the grid, with habitat within ROUTE_KM.
    rng = breeding_range(d_dir / "range.gpkg")
    keys = [k for k in starts if any(k in rr[p] for p in rr) and rng.contains(shapely.Point(starts[k][2], starts[k][3]))]
    xs, ys = transform("EPSG:4326", "EPSG:5070", [starts[k][2] for k in keys], [starts[k][3] for k in keys])
    pos = dict(zip(keys, zip(xs, ys)))
    rad = {"start": START_KM * 1000.0 / aff.a, "route": ROUTE_KM * 1000.0 / aff.a}

    def discs(a):
        return {k: {s: disc_mean(a, aff, *pos[k], rad[s]) for s in STOPS} for k in keys}

    cov = {"habitat fraction": discs(frac)}
    del frac
    keys = [k for k in keys if np.isfinite(cov["habitat fraction"][k]["route"]) and cov["habitat fraction"][k]["route"] > 0]
    det = [k for k in keys if k in rr["P0"] and total(k, "P0", "route") > 0]
    emit(f"  routes: {len(keys)} in breeding range with habitat; {len(det)} with P0 detections; "
         f"counts read {time.time() - t0:.0f} s")
    if len(det) < MIN_P0_DETECTIONS:
        emit(f"  fewer than {MIN_P0_DETECTIONS} routes with P0 detections; skipped")
        return

    old = reused(d_dir, keys)
    if REUSE:
        emit(f"  reusing {len(old)} candidates from bbs_cov{REUSE}.csv")
    if SOLVER == "cli":
        cli = CliSolver(lc, hab, aff, crs)
        del lc
        ha = lambda d: cli(d / COARSEN)  # noqa: E731
        net = lambda t, th, d: cli(d / COARSEN, d_dir / f"transmission_{t}.csv", th)  # noqa: E731
    else:
        luts = {t: lut(d_dir / f"transmission_{t}.csv")[lc] for t in TABLES}
        del lc
        ha = lambda d: visits(np.ones(shape, dtype=np.float32), hab, d / COARSEN)  # noqa: E731

        def net(t, th, d):
            p = luts[t] ** th
            p[hab] = 1.0
            return visits(p, hab, d / COARSEN)
    solved = 0
    for d in ds:
        cands = [(f"ha d{d:g}", None, None)] + [(f"net {t} t{th:g} d{d:g}", t, th) for t in TABLES for th in THETAS]
        for c, t, th in cands:
            if c in old:
                cov[c] = old[c]
                continue
            cov[c] = discs(ha(d) if t is None else net(t, th, d))
            solved += 1
        emit(f"  solves at d {d:g} done ({solved} solved so far), {time.time() - t0:.0f} s")
    default = f"net iucn t1 d{round(d_avonet, 2):g}"
    if SOLVER == "cli":
        del cli
    else:
        del luts

    def table(period, s, ks, arms, with_metrics=False):
        y = np.array([total(k, period, s) for k in ks])
        eff = np.array([[np.log(len(rr[period][k]))] for k in ks])
        lab = blocks(np.array([starts[k][3] for k in ks]), np.array([starts[k][2] for k in ks]))
        cols = {n: np.column_stack([logged(np.array([cov[c][k][s] for k in ks])) for c in cs]) for n, cs in arms.items()}
        if not with_metrics:
            return gains(y, eff, cols, lab), int((y > 0).sum())
        runs_n = np.exp(eff[:, 0])
        m = {n: metrics(eff, y, x, lab, runs_n) for n, x in cols.items()}
        m["effort only"] = metrics(eff, y, None, lab, runs_n)
        return gains(y, eff, cols, lab), int((y > 0).sum()), m

    # 1. Selection on P0.
    k0 = [k for k in keys if k in rr["P0"]]
    res0, ndet = table("P0", "route", k0, {c: (c,) for c in cov if c != "habitat fraction"})
    emit(f"\n  P0 {P0} selection: {len(k0)} routes, detections on {ndet}; route response, spatial blocks")
    for c in sorted(res0, key=lambda c: -res0[c][0])[:12]:
        emit(f"    {c:24s} {res0[c][0]:+8.1f}   beats effort {res0[c][1]}/{res0[c][2]}")
    best = {t: max((c for c in res0 if c.startswith(f"net {t} ")), key=lambda c: res0[c][0]) for t in TABLES}
    net = max(best.values(), key=lambda c: res0[c][0])
    ha = max((c for c in res0 if c.startswith("ha")), key=lambda c: res0[c][0])
    emit(f"  frozen: network {net}, habitat amount {ha}; best per table "
         + ", ".join(f"{t} {best[t]} ({res0[best[t]][0]:+.1f})" for t in TABLES) + f"; default {default}")

    with (d_dir / f"bbs_cov{SUFFIX}.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        names = list(cov)
        wr.writerow(["route", "lat", "lng"] + [f"runs_{p}" for p in rr] + [f"y_{p}_{s}" for p in rr for s in STOPS]
                    + [f"{c}|{s}" for c in names for s in STOPS])
        for k in keys:
            wr.writerow([k, starts[k][3], starts[k][2]] + [len(rr[p].get(k, [])) for p in rr]
                        + [total(k, p, s) if k in rr[p] else "" for p in rr for s in STOPS]
                        + [cov[c][k][s] for c in names for s in STOPS])

    # 2. Test periods.
    arms = {"habitat fraction": ("habitat fraction",), "habitat amount": (ha,), "network": (net,),
            "network + ha": (net, ha), "fraction + network": ("habitat fraction", net), "network default": (default,)}
    for per, yrs in (("P1", P1), ("P2", P2)):
        ks = [k for k in keys if k in rr[per]]
        for s in STOPS:
            try:
                res, ndet, m = table(per, s, ks, arms, with_metrics=True)
            except Exception as e:
                emit(f"  {per} {s}: FAILED {type(e).__name__}: {e}")
                continue

            def fmt(v):
                return f"D2 {v['D2']:.3f}  rho {v['rho']:.3f}  AUC {v['AUC']:.3f}"

            emit(f"\n  {per} {yrs}, {s} response: {len(ks)} routes, detections on {ndet}; gain over effort only "
                 f"(effort only: {fmt(m['effort only'])})")
            for a in sorted(res, key=lambda a: -res[a][0]):
                emit(f"    {a:20s} {res[a][0]:+8.1f}   beats effort {res[a][1]}/{res[a][2]}   {fmt(m[a])}")
    emit(f"\n{sp} done, {time.time() - t0:.0f} s")


def main() -> None:
    layers, bbs, table = (Path(a).expanduser() for a in sys.argv[1:4])
    rows = {r["key"]: r for r in csv.DictReader(table.open())}
    species = sys.argv[4].split(",") if len(sys.argv) > 4 else list(rows)
    starts = load_starts(bbs, ("840",))
    failed = []
    rr = {"P0": runs(bbs, P0), "P1": runs(bbs, P1), "P2": runs(bbs, P2)}
    for i, sp in enumerate(species):
        progress(i, len(species), sp)
        out = out_path(f"results_layers_{sp}{SUFFIX}.txt")
        if out.exists() and f"\n{sp} done" in out.read_text():  # resumable
            print(f"{sp}: already done, skipped", flush=True)
            continue
        lines: list[str] = []

        def emit(s: str) -> None:
            print(s, flush=True)
            lines.append(s)
            out.write_text("\n".join(lines) + "\n")

        try:
            run_species(rows[sp], layers / sp, bbs, starts, rr, emit)
        except Exception as e:  # keep going with the next species
            emit(f"{sp}: FAILED {type(e).__name__}: {e}")
            failed.append(sp)
    progress(1, 1, "done")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
