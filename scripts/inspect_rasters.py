"""Inspect one state's rasters and check how eBird cells map to raster pixels.

Recomputes the cell average of EcoScape's repopulation raster over the 3 x 3 pixels under each
eBird cell centre, and compares it with the ``avg_repop`` column of the published table.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform

from ecoqs.validation import ECOSCAPE_DIR, read_csv


def main() -> None:
    """Print raster metadata and the agreement of recomputed cell averages."""
    state_dir = Path(sys.argv[1]).expanduser()
    for name in ("habitat.tif", "terrain.tif", f"Output/{ECOSCAPE_DIR}/repopulation.tif"):
        with rasterio.open(state_dir / name) as src:
            print(name, src.shape, src.dtypes, src.nodata, src.res)
    print("crs:", rasterio.open(state_dir / "habitat.tif").crs.to_string()[:200])
    with rasterio.open(state_dir / "Output" / ECOSCAPE_DIR / "repopulation.tif") as src:
        repop = src.read(1).astype(float)
        crs, inv = src.crs, ~src.transform
    with rasterio.open(state_dir / "habitat.tif") as src:
        hab = src.read(1)
    print("repop range:", repop.min(), repop.max(), " habitat values:", np.unique(hab)[:10])
    table = read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv")
    rows = [r for r in table.values() if float(r["max_hab"]) > 0][:2000]
    xs, ys = transform("EPSG:4326", crs, [float(r["lng"]) for r in rows],
                       [float(r["lat"]) for r in rows])
    for scale in (1.0, 1.0 / 255.0):
        errs = []
        for r, x, y in zip(rows, xs, ys):
            col, row = inv * (x, y)
            i, j = int(np.floor(row)), int(np.floor(col))
            win = repop[i - 1 : i + 2, j - 1 : j + 2] * scale
            hwin = hab[i - 1 : i + 2, j - 1 : j + 2]
            if win.shape != (3, 3):
                continue
            errs.append((win.mean() - float(r["avg_repop"]), hwin.mean() - float(r["avg_hab"])))
        e = np.array(errs)
        print(f"scale {scale:.4f}: n={len(e)} median |err repop|={np.median(np.abs(e[:, 0])):.2e}"
              f" max={np.abs(e[:, 0]).max():.2e}  median |err hab|={np.median(np.abs(e[:, 1])):.2e}")


if __name__ == "__main__":
    main()
