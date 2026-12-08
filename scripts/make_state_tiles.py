"""EcoScape-style state directories for new species, cut from the 50-species layers.

The archive's US-Conform has one directory per (species, state): the state's bounding box plus
100 km, at about 300 m, holding ``habitat.tif``, ``terrain.tif`` and ``transmission_refined_1.csv``
(the eBird-refined table). This builds the same layout from ``envs/ecoscape/make_layers.py`` output:

* grid: the species' Albers 300 m layer grid, cropped to the state's bounding box plus 100 km (the
  archive used Web Mercator at 300 m / cos(lat); both methods here read the same rasters, so the
  projection does not favour either);
* ``terrain.tif``: the land cover;
* ``habitat.tif``: the IUCN habitat (``habitat_iucn.tif``, inside the eBird range), as in the paper;
* ``transmission_refined_1.csv``: the Status & Trends-refined table (the analogue of the paper's
  eBird refinement); ``transmission_iucn.csv`` is copied alongside it.

Usage: ``make_state_tiles.py <layers dir> <tiger state shp> <out root> <species> <ST,ST,...>``.
Writes ``<out root>/<species>/US-<ST>/`` and prints one line per tile.
"""

import json
import shutil
import sys
from pathlib import Path

import rasterio
import shapefile
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

PADDING = 100_000.0


def main() -> None:
    layers, tiger, root, sp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    states = sys.argv[5].split(",")
    src_dir = layers / sp
    rd = shapefile.Reader(str(tiger))
    bbox = {rec["STUSPS"]: shp.bbox for rec, shp in zip(rd.records(), rd.shapes())}  # NAD83 lon/lat
    for st in states:
        l, b, r, t = transform_bounds("EPSG:4269", "EPSG:5070", *bbox[st], densify_pts=101)
        dest = root / sp / f"US-{st}"
        dest.mkdir(parents=True, exist_ok=True)
        info = {}
        for src_name, dst_name in (("landcover.tif", "terrain.tif"), ("habitat_iucn.tif", "habitat.tif")):
            with rasterio.open(src_dir / src_name) as src:
                win = from_bounds(l - PADDING, b - PADDING, r + PADDING, t + PADDING, src.transform)
                win = win.round_offsets().round_lengths().intersection(Window(0, 0, src.width, src.height))
                a = src.read(1, window=win)
                prof = src.profile | {"height": a.shape[0], "width": a.shape[1],
                                      "transform": src.window_transform(win), "compress": "deflate"}
                with rasterio.open(dest / dst_name, "w", **prof) as dst:
                    dst.write(a, 1)
                info[dst_name] = (a.shape, int((a > 0).sum()))
        shutil.copy(src_dir / "transmission_st.csv", dest / "transmission_refined_1.csv")
        shutil.copy(src_dir / "transmission_iucn.csv", dest / "transmission_iucn.csv")
        meta = json.loads((src_dir / "meta.json").read_text())
        (dest / "tile.json").write_text(json.dumps({
            "species": sp, "state": f"US-{st}", "source": str(src_dir), "padding_m": PADDING,
            "shape": info["terrain.tif"][0], "habitat_px": info["habitat.tif"][1],
            "dispersal_px": meta["dispersal_px"], "habitat": "habitat_iucn.tif",
            "transmission_refined_1": "transmission_st.csv"}, indent=1))
        sh = info["terrain.tif"][0]
        print(f"{sp} US-{st}: {sh[0]}x{sh[1]} = {sh[0] * sh[1] / 1e6:.1f}M px, habitat {info['habitat.tif'][1]} px",
              flush=True)


if __name__ == "__main__":
    main()
