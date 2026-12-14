"""Map export for the visualization app: ecoflux, EcoScape and Omniscape on identical whole-range inputs.

Usage: ``exp_viz_export.py <layers dir> <experiment C out dir> <maps root> <species.csv> <species,...>``.

For each species this writes ``<maps root>/<species>/``:

* ``inputs/``: a whole-range tile from the 50-species layers at ``COARSEN`` x 300 m (default 2, i.e.
  600 m, the grid of experiment C), built as experiment C builds it: land cover sampled every
  ``COARSEN`` pixels, habitat = block fraction >= 0.5. Files: ``terrain.tif`` (land-cover codes,
  0 = no data), ``habitat.tif`` (IUCN habitat in the eBird range, as EcoScape in the paper and
  ``ecoscape-new``), ``transmission_refined_1.csv`` (the Status & Trends-refined table, EcoScape's
  "refined" table), ``permeability.tif`` (table[terrain], 1 on habitat: the ecoflux input),
  ``transmission.tif`` (Omniscape conductance, built as the EcoScape archive built it in
  ``Notebooks/Layers/PrepareOmniscapeLayers.ipynb``: ``1 + 10 * max(table[terrain], habitat)``;
  no-data terrain is no data), and ``habitat_c.tif`` (experiment C's habitat, for the pick).
* ``ecoflux/psi.tif``: expected visits, theta 1, the same table and habitat, length d (the head-to-head
  "network default" of ``ecoscape-new``); ``ecoflux/current.tif``: the node current of that solve
  (half the sum of absolute edge currents, as ``ecoqs.omniscape.killed_current``), the analogue of
  Omniscape's cumulative current; ``ecoflux/pick.tif``: experiment C's frozen (table, theta, d) pick
  on experiment C's habitat.
* ``ecoscape/repopulation.tif``: EcoScape 0.2.3 in the paper's accuracy configuration
  (``envs/ecoscape/run_ecoscape_paper.py``), seed ``ECOSCAPE_SEED`` (default 1). Optional method
  ``ecoscape-flow``: ``ecoscape/flow.tif`` from a separate run with smaller tiles and batches (see
  ``run_ecoscape``).
* ``omniscape/cum_currmap.tif``: Omniscape (``envs/omniscape/run_omniscape.jl``, block 3, raw
  cumulative current), radius d, Circuitscape cg+amg; cholmod if cg+amg fails.
* ``manifest.json``: grid, d, versions, wall times, solvers and input checks.

One d for all three methods: ``int(dispersal_px / COARSEN)`` (the archive's int() of the HWI
dispersal, at this grid): ecoflux's length, EcoScape's median round budget and Omniscape's radius,
as in the paper's comparisons.

Resumable: a method whose output exists is skipped. ``METHODS`` (default ``inputs,ecoflux,ecoscape,
omniscape``; add ``ecoscape-flow`` for EcoScape's flow raster) selects the methods. ``OMNISCAPE_THREADS`` (default 4) sets Julia's threads. A species
that fails is reported and the script exits 1 after the others.
"""

import csv
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window

from ecoqs.network import DIRS, neighbour_values
from ecoqs.out import out_path, progress

REPO = Path(__file__).resolve().parents[1]
ENVS = REPO / "envs"
COARSEN = int(os.environ.get("COARSEN", "2"))
METHODS = os.environ.get("METHODS", "inputs,ecoflux,ecoscape,omniscape").split(",")
SEED = os.environ.get("ECOSCAPE_SEED", "1")
THREADS = os.environ.get("OMNISCAPE_THREADS", "4")
RTOL = "1e-6"


def lut(path: Path) -> np.ndarray:
    t = np.zeros(65536, dtype=np.float32)
    with path.open() as f:
        for r in csv.DictReader(f):
            t[int(r["map_code"])] = float(r["transmission"])
    return t


def write(path: Path, a: np.ndarray, aff, crs, nodata=None) -> None:
    prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype.name, crs=crs,
                transform=aff, compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
    if nodata is not None:
        prof["nodata"] = nodata
    tmp = path.with_suffix(".partial.tif")
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(a, 1)
    tmp.rename(path)


def coarse_habitat(path: Path, f: int, shape) -> np.ndarray:
    with rasterio.open(path) as src:
        h = (src.read(1) > 0).astype(np.float32)
    H, W = shape[0] * f, shape[1] * f
    return h[:H, :W].reshape(shape[0], f, shape[1], f).mean(axis=(1, 3)) >= 0.5


def build_inputs(src: Path, dst: Path) -> dict:
    dst.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src / "landcover.tif") as s:
        lc, aff, crs = s.read(1), s.transform, s.crs
    f = COARSEN
    H, W = lc.shape[0] // f * f, lc.shape[1] // f * f
    terrain = lc[:H:f, :W:f].copy()
    del lc
    aff = aff * Affine.scale(f)
    hab = coarse_habitat(src / "habitat_iucn.tif", f, terrain.shape)
    hab_c = coarse_habitat(src / "habitat.tif", f, terrain.shape)
    hab &= terrain > 0
    hab_c &= terrain > 0
    table = lut(src / "transmission_st.csv")
    p = table[terrain]
    on_hab = p[hab]
    p[hab] = 1.0
    cond = np.where(terrain > 0, 1.0 + 10.0 * p, -9999.0).astype(np.float32)
    write(dst / "terrain.tif", terrain, aff, crs, nodata=0)
    write(dst / "habitat.tif", hab.astype(np.uint16), aff, crs)
    write(dst / "habitat_c.tif", hab_c.astype(np.uint16), aff, crs)
    write(dst / "permeability.tif", p.astype(np.float32), aff, crs)
    write(dst / "transmission.tif", cond, aff, crs, nodata=-9999.0)
    shutil.copy(src / "transmission_st.csv", dst / "transmission_refined_1.csv")
    shutil.copy(src / "transmission_iucn.csv", dst / "transmission_iucn.csv")
    return {"shape": list(terrain.shape), "res_m": aff.a, "habitat_px": int(hab.sum()),
            "habitat_c_px": int(hab_c.sum()), "data_px": int((terrain > 0).sum()),
            "habitat_table_transmission_min": float(on_hab.min()) if on_hab.size else None,
            "habitat_table_transmission_lt1_frac": float((on_hab < 1).mean()) if on_hab.size else None}


def node_current(psi: np.ndarray, p: np.ndarray, q: float) -> np.ndarray:
    """Node current of the killed network from its visit map: edge current u -> v is
    c_uv (phi_u - phi_v) = alpha (p_v psi_u - p_u psi_v), alpha = (1 - q) / 8; node current is half
    the sum of absolute edge currents over the eight neighbours."""
    alpha = (1.0 - q) / 8.0
    psi = psi.astype(np.float64)
    p = p.astype(np.float64)
    node = np.zeros(psi.shape)
    for k in range(4):
        dr, dc = DIRS[k]
        a = np.abs(alpha * (neighbour_values(p, dr, dc) * psi - p * neighbour_values(psi, dr, dc)))
        node += a
        node += neighbour_values(a, -dr, -dc)
    return (0.5 * node).astype(np.float32)


def ecoflux_solve(args: list, out: Path) -> dict:
    t0 = time.time()
    tmp = out.with_suffix(".partial.tif")
    r = subprocess.run(["ecoflux", "solve", *map(str, args), "--rtol", RTOL, "-o", str(tmp)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ecoflux solve failed ({r.returncode}): {r.stderr[-2000:]}")
    tmp.rename(out)
    side = tmp.with_suffix(".toml")  # the CLI's run record: version, device, iterations, residual
    info = {"seconds": round(time.time() - t0, 2)}
    if side.exists():
        rec = side.read_text()
        side.rename(out.with_suffix(".toml"))
        for k in ("iterations", "relative_residual", "converged", "solve_seconds", "device"):
            m = re.search(rf"^{k} = (.+)$", rec, re.M)
            if m:
                info[k] = m[1].strip('"')
    return info


def run_ecoflux(sd: Path, d: int, pick, emit) -> dict:
    out = sd / "ecoflux"
    out.mkdir(exist_ok=True)
    i = sd / "inputs"
    info = {}
    if not (out / "psi.tif").exists():
        info["psi"] = ecoflux_solve(["--habitat", i / "habitat.tif", "--permeability", i / "permeability.tif",
                                     "-d", d], out / "psi.tif")
        emit(f"    ecoflux psi (d {d}): {info['psi']}")
    if not (out / "current.tif").exists():
        with rasterio.open(out / "psi.tif") as s:
            psi, aff, crs = s.read(1), s.transform, s.crs
        with rasterio.open(i / "permeability.tif") as s:
            p = s.read(1)
        write(out / "current.tif", node_current(psi, p, 1.5 / d**2), aff, crs)
        emit("    ecoflux node current written")
    if pick and not (out / "pick.tif").exists():
        tab, th, d_pick = pick
        info["pick"] = ecoflux_solve(["--habitat", i / "habitat_c.tif", "--terrain", i / "terrain.tif",
                                      "--table", i / f"transmission_{'refined_1' if tab == 'st' else 'iucn'}.csv",
                                      "--theta", f"{th:g}", "-d", f"{d_pick / COARSEN:.6g}"], out / "pick.tif")
        emit(f"    ecoflux experiment C pick ({tab}, theta {th:g}, d {d_pick:g} at 300 m): {info['pick']}")
    return info


def run_ecoscape(sd: Path, d: int, emit, flow: bool = False) -> dict:
    """EcoScape in the paper's accuracy configuration on the whole grid (one process). Repopulation only:
    EcoScape then runs without gradients and its memory stays small. With ``flow``, a second, separate
    run writes EcoScape's flow raster; it keeps the autograd graph of every propagation step, so it uses
    tiles of ``ECOSCAPE_FLOW_TILE`` px (default 500) and batches of ``ECOSCAPE_FLOW_BATCH`` (default 5),
    still 1000 simulations; its repopulation is discarded."""
    out = sd / "ecoscape"
    target = out / ("flow.tif" if flow else "repopulation.tif")
    if target.exists():
        return {}
    out.mkdir(exist_ok=True)
    i = sd / "inputs"
    rep = out / ("repopulation-flowrun.partial.tif" if flow else "repopulation.partial.tif")
    cmd = [ENVS / "ecoscape/.venv/bin/python", "-u", ENVS / "ecoscape/run_ecoscape_paper.py", i / "habitat.tif",
           i / "terrain.tif", i / "transmission_refined_1.csv", d, "mps", rep, SEED]
    env = dict(os.environ)
    info = {"seed": SEED}
    if flow:
        cmd.append(out / "flow.partial.tif")
        info |= {"tile": os.environ.get("ECOSCAPE_FLOW_TILE", "500"), "batch": os.environ.get("ECOSCAPE_FLOW_BATCH", "5")}
        env |= {"ECOSCAPE_TILE": info["tile"], "ECOSCAPE_BATCH": info["batch"]}
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=env)
    if r.returncode:
        for f in (rep, out / "flow.partial.tif"):
            f.unlink(missing_ok=True)
        raise RuntimeError(f"EcoScape failed: {r.stderr[-1500:]}")
    if flow:
        rep.unlink()
        (out / "flow.partial.tif").rename(target)
    else:
        rep.rename(target)
    info["seconds"] = round(time.time() - t0, 1)
    emit(f"    EcoScape {'flow' if flow else 'repopulation'} (paper configuration, d {d}, seed {SEED}): {info['seconds']:.0f} s")
    return info


def crop(src_dir: Path, dest: Path, size: int) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("habitat.tif", "transmission.tif"):
        with rasterio.open(src_dir / name) as src:
            sr, sc = min(size, src.height), min(size, src.width)
            win = Window((src.width - sc) // 2, (src.height - sr) // 2, sc, sr)
            prof = src.profile | {"height": sr, "width": sc, "transform": src.window_transform(win), "tiled": False}
            prof.pop("blockxsize", None), prof.pop("blockysize", None)
            with rasterio.open(dest / name, "w", **prof) as dst:
                dst.write(src.read(1, window=win), 1)


def run_omniscape(sd: Path, d: int, emit) -> dict:
    out = sd / "omniscape"
    if (out / "cum_currmap.tif").exists():
        return {}
    work = sd / "omniscape-work"
    shutil.rmtree(work, ignore_errors=True)
    crop(sd / "inputs", work / "warmup_input", 4 * d + 50)
    for solver in ("cg+amg", "cholmod"):
        cmd = ["julia", f"--project={ENVS / 'omniscape'}", "-t", THREADS, ENVS / "omniscape/run_omniscape.jl",
               sd / "inputs", work / "warmup_input", d, 3, work, solver]
        t0 = time.time()
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
        if r.returncode == 0:
            out.mkdir(exist_ok=True)
            shutil.move(work / "omniscape" / "cum_currmap.tif", out / "cum_currmap.tif")
            shutil.rmtree(work, ignore_errors=True)
            emit(f"    Omniscape (radius {d}, {solver}, {THREADS} threads): {time.time() - t0:.0f} s")
            return {"seconds": round(time.time() - t0, 1), "solver": solver, "threads": THREADS}
        emit(f"    Omniscape {solver} failed: {(r.stderr or r.stdout)[-600:]}")
    raise RuntimeError("Omniscape failed with cg+amg and cholmod")


def frozen_pick(c_out: Path, sp: str):
    files = sorted(c_out.glob(f"results_layers_{sp}_600m*.txt"))  # "_wide" runs add a tag to the name
    if not files:
        return None
    m = re.search(r"frozen: network net (\w+) t([\d.]+) d([\d.]+),", files[0].read_text())
    return (m[1], float(m[2]), float(m[3])) if m else None


def main() -> None:
    layers, c_out, root, table = (Path(a).expanduser() for a in sys.argv[1:5])
    species = sys.argv[5].split(",")
    rows = {r["key"]: r for r in csv.DictReader(table.open())}
    log = out_path("results_viz_export.txt").open("a")

    def emit(s: str) -> None:
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    failed = []
    for n, sp in enumerate(species):
        progress(n, len(species), sp)
        sd = root / sp
        sd.mkdir(parents=True, exist_ok=True)
        # One run per species at a time: two overlapping runs shared the *.partial.tif names and the
        # omniscape-work directory and clobbered each other (2026-12-09/10). The lock dies with the process.
        lock = (sd / ".lock").open("w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            emit(f"# {sp}: SKIPPED, another run holds {sd / '.lock'}")
            failed.append(f"{sp}:locked")
            continue
        mpath = sd / "manifest.json"
        man = json.loads(mpath.read_text()) if mpath.exists() else {}
        row = rows[sp]
        d = int(float(row["dispersal_px"]) / COARSEN)
        pick = frozen_pick(c_out, sp)
        man.update({"species": sp, "common": row["common"], "sci": row["sci"], "group": row["group"],
                    "coarsen": COARSEN, "d_px": d, "dispersal_px_300m": float(row["dispersal_px"]),
                    "hwi": row["hwi"], "aou": row["aou"],
                    "pick": dict(zip(("table", "theta", "d_px_300m"), pick)) if pick else None})
        emit(f"# {sp}: {row['common']} ({row['group']}); d {d} px at {300 * COARSEN} m")
        if "inputs" in METHODS and not (sd / "inputs" / "transmission.tif").exists():
            t0 = time.time()
            man["inputs"] = build_inputs(layers / sp, sd / "inputs")
            emit(f"    inputs {man['inputs']} ({time.time() - t0:.0f} s)")
        for m, fn in (("ecoflux", lambda: run_ecoflux(sd, d, pick, emit)),
                      ("ecoscape", lambda: run_ecoscape(sd, d, emit)),
                      ("ecoscape-flow", lambda: run_ecoscape(sd, d, emit, flow=True)),
                      ("omniscape", lambda: run_omniscape(sd, d, emit))):
            if m not in METHODS:
                continue
            try:  # methods are independent: one failing does not stop the others
                info = fn()
                if info:
                    man.setdefault("runs", {})[m] = info
                    man.setdefault("errors", {}).pop(m, None)
            except Exception as e:  # noqa: BLE001
                emit(f"    {m} FAILED: {e}")
                man.setdefault("errors", {})[m] = str(e)[-500:]
                failed.append(f"{sp}:{m}")
            mpath.write_text(json.dumps(man, indent=1))
        mpath.write_text(json.dumps(man, indent=1))
    progress(len(species), len(species))
    emit(f"done; failed: {', '.join(failed) or 'none'}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
