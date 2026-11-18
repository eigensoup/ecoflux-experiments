"""Rerun EcoScape's paper configuration on an archive state and compare with the published raster.

EcoScape is Monte Carlo (1000 simulations), so a rerun matches only up to sampling noise. Reported
on habitat pixels: Pearson and Spearman correlation and the relative L1 difference between the
rerun and the published ``repopulation.tif``. The archive's ``EstimateAccuracy.ipynb`` gives the
expected noise scale. Also records wall time (background priority, for budgeting only).

The rasters are compared on the intersection of their grids: the published Cv4 rasters are trimmed
by 100 px per side, while the notebook's border 4d with the current library (0.2.3) trims 4d, so
the published rasters were evidently written by an earlier library version. A rerun already in the
output directory is reused (seconds then reads nan).

Usage: ``check_ecoscape_paper.py <US-Conform dir> <species:state:d> <device>``. Appends to
results_ecoscape_paper_check.tsv in out/.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy.stats import spearmanr

from ecoqs.out import out_dir, out_path
from ecoqs.validation import ECOSCAPE_DIR

ENV = Path(__file__).resolve().parents[1] / "envs" / "ecoscape"


def common(*paths: Path) -> list[np.ndarray]:
    """Each raster on the intersection of their grids (same pixel size, integer offsets)."""
    srcs = [rasterio.open(p) for p in paths]
    t0 = srcs[0].transform
    box = [(round((s.transform.c - t0.c) / t0.a), round((s.transform.f - t0.f) / t0.e), s.width, s.height)
           for s in srcs]
    c0, r0 = max(b[0] for b in box), max(b[1] for b in box)
    c1, r1 = min(b[0] + b[2] for b in box), min(b[1] + b[3] for b in box)
    return [s.read(1, window=((r0 - b[1], r1 - b[1]), (c0 - b[0], c1 - b[0]))).astype(float)
            for s, b in zip(srcs, box)]


def main() -> None:
    conform, case, device = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    sp, st, d = case.split(":")
    sd = conform / sp / st
    out = out_dir() / f"{sp}_{st}_repopulation.tif"
    cmd = [ENV / ".venv/bin/python", "-u", ENV / "run_ecoscape_paper.py", sd / "habitat.tif", sd / "terrain.tif",
           sd / "transmission_refined_1.csv", d, device, out]
    secs = float("nan")
    if not out.exists():
        print("$", " ".join(map(str, cmd)), flush=True)
        res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
        sys.stdout.write(res.stdout[-3000:])
        sys.stderr.write(res.stderr[-3000:])
        if res.returncode:
            sys.exit(res.returncode)
        secs = float(res.stdout.rsplit("seconds=", 1)[1].split()[0])

    hab, pub, new = common(sd / "habitat.tif", sd / "Output" / ECOSCAPE_DIR / "repopulation.tif", out)
    m = (hab > 0) & np.isfinite(pub) & np.isfinite(new)
    a, b = pub[m], new[m]
    pear = float(np.corrcoef(a, b)[0, 1])
    spear = float(spearmanr(a[:: max(1, a.size // 200_000)], b[:: max(1, a.size // 200_000)])[0])
    rel = float(np.abs(a - b).sum() / np.abs(a).sum())
    table = out_path("results_ecoscape_paper_check.tsv")
    if not table.exists():
        table.write_text("species\tstate\td\tdevice\tseconds\thabitat_px\tpearson\tspearman\trel_l1\n")
    with table.open("a") as f:
        f.write(f"{sp}\t{st}\t{d}\t{device}\t{secs:.1f}\t{int(m.sum())}\t{pear:.4f}\t{spear:.4f}\t{rel:.4f}\n")
    print(f"{sp} {st} d={d}: {secs:.0f} s; pearson {pear:.4f}, spearman {spear:.4f}, rel L1 {rel:.4f}", flush=True)


if __name__ == "__main__":
    main()
