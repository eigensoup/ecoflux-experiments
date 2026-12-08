"""CG iterations on real landscapes against the bound and against the geometry of open terrain.

Usage: ``uv run python -u exp_iterations_geometry.py <layers dir> <species.csv> <C run out dir> <species,...>``.
Output: iterations_geometry.tsv, one row per species and configuration.

The paper's bound (thm:sweeps) is about (ell/2) ln(2 ell/delta) iterations for a residual test delta,
and it is numerically sharp on open lattices. On land-cover rasters the observed counts are far below
it. The conjecture (paper, Outlook item 4): eigenvalues of I - S near q need fully permeable regions
about ell wide. For each of the 50 species of the C run (600 m grids), at two configurations --
``default`` (IUCN table, theta 1, AVONET d) and ``pick`` (the C run's frozen table, theta, d) -- we
record:

* iterations of ``ecoflux solve`` at rtol ``RTOL`` (default 1e-6, as in the paper's timings) and the
  bound;
* geometry of the open set O = {p >= 0.999} (habitat has p = 1): its share of passable pixels, the
  radius R of the largest disc inside O (Euclidean distance transform) and R/ell, and the area of its
  largest 8-connected component in units of ell^2.

Each solve is one GPU run of the Rust CLI (threads capped by RAYON_NUM_THREADS); nothing is scored.
"""

import csv
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from ecoqs.out import out_path, progress
from exp_bbs_distinct import COARSEN, frozen, layers
from exp_bbs_layers import lut

RTOL = float(__import__("os").environ.get("RTOL", "1e-6"))
COLS = ["species", "group", "config", "table", "theta", "d_300m", "ell_px", "rows", "cols", "passable_px",
        "habitat_share", "open_share", "R_open_px", "R_over_ell", "largest_open_ell2", "iterations", "bound",
        "iterations_over_bound", "solve_s"]


def iterations(p, hab, aff, crs, ell):
    with tempfile.TemporaryDirectory(prefix="iters-") as tmp:
        prof = dict(driver="GTiff", height=p.shape[0], width=p.shape[1], count=1, dtype="float32", crs=crs,
                    transform=aff, compress="deflate", tiled=True)
        for name, a in (("p", p), ("h", hab)):
            with rasterio.open(Path(tmp) / f"{name}.tif", "w", **prof) as dst:
                dst.write(a.astype(np.float32), 1)
        r = subprocess.run(["ecoflux", "solve", "--habitat", f"{tmp}/h.tif", "--permeability", f"{tmp}/p.tif",
                            "-d", f"{ell:g}", "--rtol", f"{RTOL:g}", "-o", f"{tmp}/v.tif"],
                           capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"ecoflux solve failed: {r.stderr[-1000:]}")
        text = r.stdout + r.stderr
        m = re.search(r"(\d+) iterations", text)
        s = re.search(r"solve ([\d.]+) s", text)
        return int(m.group(1)), float(s.group(1)) if s else float("nan")


def geometry(p, hab, ell):
    passable = p > 0
    open_ = p >= 0.999
    R = float(ndimage.distance_transform_edt(open_).max()) if open_.any() else 0.0
    lab, n = ndimage.label(open_, structure=np.ones((3, 3)))
    big = int(np.bincount(lab.ravel())[1:].max()) if n else 0
    return dict(passable_px=int(passable.sum()), habitat_share=float(hab.sum() / passable.sum()),
                open_share=float(open_.sum() / passable.sum()), R_open_px=R, R_over_ell=R / ell,
                largest_open_ell2=big / ell**2)


def main() -> None:
    layers_dir, table, c_out = (Path(a).expanduser() for a in sys.argv[1:4])
    rows = {r["key"]: r for r in csv.DictReader(table.open())}
    species = sys.argv[4].split(",") if len(sys.argv) > 4 else list(rows)
    path = out_path("iterations_geometry.tsv")
    done = set()
    if path.exists():  # resumable
        done = {(r["species"], r["config"]) for r in csv.DictReader(path.open(), delimiter="\t")}
    new = not path.exists()
    with path.open("a", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t")
        if new:
            wr.writerow(COLS)
        for i, sp in enumerate(species):
            progress(i, len(species), sp)
            row = rows[sp]
            t, th, d = frozen(c_out, sp)
            configs = {"default": ("iucn", 1.0, round(float(row["dispersal_px"]), 2)), "pick": (t, th, d)}
            try:
                lc, hab, aff, crs = layers(layers_dir / sp)
                for name, (tab, theta, d300) in configs.items():
                    if (sp, name) in done:
                        continue
                    t0 = time.time()
                    ell = d300 / COARSEN
                    p = lut(layers_dir / sp / f"transmission_{tab}.csv")[lc] ** theta
                    p[hab] = 1.0
                    it, secs = iterations(p, hab, aff, crs, ell)
                    g = geometry(p, hab, ell)
                    bound = ell / 2 * np.log(2 * ell / RTOL)
                    vals = dict(species=sp, group=row["group"], config=name, table=tab, theta=theta, d_300m=d300,
                                ell_px=ell, rows=p.shape[0], cols=p.shape[1], **g, iterations=it,
                                bound=round(bound, 1), iterations_over_bound=round(it / bound, 3), solve_s=secs)
                    wr.writerow([f"{vals[c]:.4g}" if isinstance(vals[c], float) else vals[c] for c in COLS])
                    fh.flush()
                    print(f"{sp} {name}: ell {ell:g}, {it} iterations (bound {bound:.0f}), open share "
                          f"{g['open_share']:.2f}, R/ell {g['R_over_ell']:.2f}, {time.time() - t0:.0f} s", flush=True)
                    del p
                del lc, hab
            except Exception as e:  # keep going with the next species
                print(f"{sp}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
    progress(1, 1, "done")
