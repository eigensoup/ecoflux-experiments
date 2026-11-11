"""Infer how the published runs turned land cover into permeability.

Maps ``terrain.tif`` through ``transmission_refined_1.csv`` and compares the result, raised to
a few candidate exponents, with the Omniscape conductance raster, which the paper describes
as ``G = 1 + 10 p``.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio


def main() -> None:
    """Print the fit of candidate permeability exponents."""
    root = Path(sys.argv[1]).expanduser()
    species, state = sys.argv[2], sys.argv[3]
    state_dir = root / species / state
    with (state_dir / "transmission_refined_1.csv").open() as f:
        table = {int(r["map_code"]): float(r["transmission"]) for r in csv.DictReader(f)}
    with rasterio.open(state_dir / "terrain.tif") as src:
        terrain = src.read(1)
    with rasterio.open(root / "Omniscape" / species / state / "transmission.tif") as src:
        cond = src.read(1).astype(float)
    print("terrain", terrain.shape, "omniscape conductance", cond.shape,
          "range", np.nanmin(cond), np.nanmax(cond))
    lut = np.zeros(int(terrain.max()) + 1)
    for code, t in table.items():
        if code < lut.size:
            lut[code] = t
    t = lut[terrain]
    if t.shape != cond.shape:
        print("shapes differ; skipping comparison")
        return
    # Only pixels whose permeability is strictly between 0 and 1 discriminate the exponents.
    ok = np.isfinite(cond) & (cond > 0) & (t > 0.01) & (t < 0.99)
    print("discriminating pixels:", int(ok.sum()))
    for exponent in (1.0, 0.3, 1 / 0.3):
        g = 1 + 10 * t**exponent
        print(f"exponent {exponent:.3f}: median |G - (1 + 10 t^e)| = {np.median(np.abs(g[ok] - cond[ok])):.2e}")


if __name__ == "__main__":
    main()
