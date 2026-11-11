"""Check 1 for the single grid: reproduce EcoScape's published per-state layers from source.

Usage: ``uv run python exp_grid_reproduce.py <data dir> [species] [states]``, where ``<data dir>``
holds ``US-Conform`` and ``terrain_inputs``. Output: results_grid_reproduce.txt.

For each species and state, rebuild land cover and habitat on the published raster's own grid with
``ecoqs.grid.build_layers`` and compare pixel by pixel with ``terrain.tif`` and ``habitat.tif``.
Agreement here means the habitat rule and the warp are reproduced, so a single grid built the same
way differs from EcoScape's layers only in the grid.
"""

import sys
from pathlib import Path

import numpy as np
import rasterio

from ecoqs.out import out_path
from ecoqs.grid import HABITAT_CODES, STATES, build_layers, state_grid

OUT = out_path("results_grid_reproduce.txt")


def main() -> None:
    data = Path(sys.argv[1]).expanduser()
    species_list = sys.argv[2].split(",") if len(sys.argv) > 2 else list(STATES)
    landcover = data / "terrain_inputs" / "iucn_habitatclassification_composite_lvl2_ver004.tif"
    lines = []
    for sp in species_list:
        states = sys.argv[3].split(",") if len(sys.argv) > 3 else STATES[sp]
        for st in states:
            sd = data / "US-Conform" / sp / f"US-{st}"
            grid = state_grid(sd / "terrain.tif")
            terrain, habitat = build_layers(grid, landcover, data / "US-Conform" / sp / "range_map_2022.gpkg",
                                            HABITAT_CODES[sp])
            with rasterio.open(sd / "terrain.tif") as s:
                t0 = s.read(1)
            with rasterio.open(sd / "habitat.tif") as s:
                h0 = s.read(1) > 0
            h1 = habitat > 0
            t_agree = float((terrain == t0).mean())
            h_agree = float((h1 == h0).mean())
            both = int((h1 & h0).sum())
            union = int((h1 | h0).sum())
            line = (f"{sp} US-{st} {grid.shape[0]}x{grid.shape[1]}: land cover agrees on {100 * t_agree:.4f}% "
                    f"of pixels; habitat agrees on {100 * h_agree:.4f}%, habitat IoU {both / max(union, 1):.4f} "
                    f"(published {int(h0.sum())}, rebuilt {int(h1.sum())})")
            print(line, flush=True)
            lines.append(line)
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
