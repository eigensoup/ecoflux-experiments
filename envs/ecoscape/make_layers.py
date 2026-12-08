"""EcoScape-style input layers for one species, from IUCN, eBird Status & Trends and AVONET.

Runs in envs/ecoscape/.venv (launched by scripts/exp_layers.py). For species ``key`` in
species/species.csv it writes, under ``<out>/<key>/``:

* ``range.gpkg``: eBird Status & Trends smoothed 9 km range (``ST_YEAR``);
* ``landcover.tif``: the Jung et al. IUCN level-2 land cover warped to Albers (EPSG:5070) at 300 m
  by nearest neighbour, over the range's bounding box (clipped to the contiguous US) plus 100 km:
  EcoScape's resampling and padding (EcoScape itself used per-state Web Mercator grids). It is a
  window of ``<out>/_grid/conus_landcover.tif``, warped once (see ``conus_landcover``);
* ``abundance_3km.tif`` and ``abundance_by_class.csv``: Status & Trends breeding-season (or
  year-round) mean abundance, and its mean over the pixels of each land-cover class in the range;
* ``habitat_iucn.tif``: range intersected with the IUCN habitat classes (``ecoscape_layers``):
  ``forest`` (100-109) for forest species, as EcoScape did for Steller's Jay and Pileated
  Woodpecker (``forest_add308`` for Acorn Woodpecker, as published), ``allsuitable`` otherwise;
* ``habitat.tif``: the same with the IUCN classes augmented by abundance: any class in the same
  IUCN level-1 group as a listed habitat class (e.g. shrubland, 3.x), with at least ``MIN_PX``
  pixels in the range and mean abundance at least ``ADD_FRACTION`` of the best IUCN habitat
  class's. IUCN lists can miss a core sub-type (Wrentit: chaparral 3.8, listed as 3.5 and 3.7);
  the group restriction stops the 3 km abundance blur from adding neighbouring classes such as
  pasture. The added classes are listed in ``meta.json``;
* ``resistance.csv``: IUCN classes, resistance 0 (major importance), 0.1 (suitable), 1 (other);
* two permeability tables, ``map_code,transmission``, both with added habitat classes at
  resistance 0 and urban (1405) at resistance 1, as in EcoScape's refinement:
  - ``transmission_iucn.csv``: unrefined, t_c = (1 - r_c) ** 0.3;
  - ``transmission_st.csv``: EcoScape's refinement (RefineResistanceWithEbirdData.ipynb),
    t_c = max(1 - r_c, min(1, f_c / f_max)) ** 0.3, with f_c the class's mean abundance and f_max
    its maximum over habitat classes. EcoScape takes f_c from eBird checklists at 300 m; the
    3 km Status & Trends surface blurs across classes, so this table is flatter (stated
    substitution until EBD access, when a third, checklist-refined table will be added);
* ``meta.json``: sources, versions, assessment, refine method, added classes, dispersal (AVONET).

Usage: make_layers.py <species.csv> <key> <iucn landcover tif> <out dir>
Keys are read from the macOS Keychain (services iucn-redlist-api and ebird-st).
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import rasterio.features
import rasterio.windows
import requests
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import shape

from ecoscape_layers import LayerGenerator, warp
from ecoscape_layers.constants import HAB_308
from ecoscape_layers.utils import reproject_shapefile

sys.path.insert(0, str(Path(__file__).parent))
from redlist_v4 import keychain, use_v4  # noqa: E402

ST_YEAR = 2023
CRS = "EPSG:5070"
RES = 300.0
PADDING = 100_000.0
PIXEL_KM = 0.3
MIN_PX = 1000        # classes with fewer pixels in the range are too small to judge by abundance
ADD_FRACTION = 0.5   # add a class as habitat if its abundance is >= this fraction of the best IUCN class
URBAN = 1405
REFINE = {"eastern forest": "forest", "western forest": "forest",
          "grassland": "allsuitable", "shrubland": "allsuitable", "wetland": "allsuitable"}
ARCHIVE_REFINE = {"acowoo": "forest_add308", "stejay": "forest", "pilwoo": "forest"}


def st_fetch(obj: str, key: str, dest: Path) -> Path:
    if not dest.exists():
        r = requests.get("https://st-download.ebird.org/v1/fetch", params={"objKey": obj, "key": key}, timeout=300)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def season_band(path: Path) -> tuple[int, str]:
    """1-based band of the breeding (else year-round) season in a Status & Trends seasonal raster."""
    with rasterio.open(path) as src:
        names = [(d or "") for d in src.descriptions]
    for want in ("breeding", "resident", "year_round"):
        for i, n in enumerate(names):
            if want in n.lower():
                return i + 1, n
    return 1, names[0] if names else ""


def write_table(path: Path, table: dict[int, float]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["map_code", "transmission"])
        w.writerows([c, f"{t:.6g}"] for c, t in sorted(table.items()))


def conus_landcover(iucn_lc: Path, out: Path) -> Path:
    """The land cover warped once to the contiguous US (plus padding) on the 300 m Albers lattice.

    Species grids are windows of this raster: their bounds are multiples of ``RES`` like its own,
    and nearest-neighbour resampling picks each target pixel's source independently of the
    extent, so a window equals a per-species warp (which took ~30 min each from the global file).
    """
    path = out / "_grid" / "conus_landcover.tif"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        cx0, cy0, cx1, cy1 = transform_bounds("EPSG:4326", CRS, -125.0, 24.0, -66.5, 49.5)
        b = (float(np.floor((cx0 - PADDING) / RES) * RES), float(np.floor((cy0 - PADDING) / RES) * RES),
             float(np.ceil((cx1 + PADDING) / RES) * RES), float(np.ceil((cy1 + PADDING) / RES) * RES))
        tmp = path.with_suffix(".tmp.tif")
        warp(str(iucn_lc), str(tmp), CRS, RES, bounds=b, padding=0, resampling="near")
        tmp.rename(path)
    return path


def crop(src_path: Path, dst_path: Path, bounds) -> None:
    """Window ``bounds`` (on the same lattice) of ``src_path``, written as an LZW GeoTIFF."""
    with rasterio.open(src_path) as src:
        win = rasterio.windows.from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        prof = src.profile | {"height": win.height, "width": win.width, "transform": src.window_transform(win),
                              "compress": "lzw", "tiled": True, "blockxsize": 512, "blockysize": 512}
        tmp = dst_path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(src.read(1, window=win, boundless=True, fill_value=0), 1)
    tmp.rename(dst_path)


def main() -> None:
    species_csv, key, iucn_lc, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    sp = next(r for r in csv.DictReader(species_csv.open()) if r["key"] == key)
    code, group = sp["ebird"], sp["group"]
    refine = ARCHIVE_REFINE[key] if group == "archive" else REFINE[group]
    d = out / key
    d.mkdir(parents=True, exist_ok=True)
    iucn, ebird = keychain("iucn-redlist-api"), keychain("ebird-st")

    # Range and grid.
    rng = st_fetch(f"{ST_YEAR}/{code}/ranges/{code}_range_smooth_9km_{ST_YEAR}.gpkg", ebird, d / "range.gpkg")
    geom = shape(reproject_shapefile(str(rng), CRS, "range")[0]["geometry"])
    x0, y0, x1, y1 = geom.bounds
    cx0, cy0, cx1, cy1 = transform_bounds("EPSG:4326", CRS, -125.0, 24.0, -66.5, 49.5)
    x0, y0, x1, y1 = max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)
    bounds = (float(np.floor((x0 - PADDING) / RES) * RES), float(np.floor((y0 - PADDING) / RES) * RES),
              float(np.ceil((x1 + PADDING) / RES) * RES), float(np.ceil((y1 + PADDING) / RES) * RES))
    lc = d / "landcover.tif"
    if not lc.exists():
        crop(conus_landcover(iucn_lc, out), lc, bounds)

    # IUCN habitat classes and resistance.
    gen = use_v4(LayerGenerator(iucn, ebird, landcover_fn=str(lc)), iucn, ebird)
    gen.get_range_from_ebird = lambda _code, path: None  # range.gpkg is already in place
    sci = gen.redlist.get_scientific_name(code)
    habs = gen.redlist.get_habitat_data(sci)
    if refine == "forest_add308" and not any(h["code"] == "3.8" for h in habs):
        habs = habs + [HAB_308]
    iucn_classes = sorted(set(gen.get_good_terrain(habs, refine)))
    gen.generate_habitat(code, habitat_fn=str(d / "habitat_iucn.tif"), resistance_dict_fn=str(d / "resistance.csv"),
                         range_fn=str(rng), refine_method=refine)
    resistance = {int(r["map_code"]): float(r["resistance"]) for r in csv.DictReader((d / "resistance.csv").open())}

    # Breeding-season abundance per land-cover class within the range.
    ab_tif = st_fetch(f"{ST_YEAR}/{code}/seasonal/{code}_abundance_seasonal_mean_3km_{ST_YEAR}.tif", ebird,
                      d / "abundance_3km.tif")
    band, band_name = season_band(ab_tif)
    with rasterio.open(lc) as L, rasterio.open(ab_tif) as A:
        cls = L.read(1)
        ab = np.full(cls.shape, np.nan, dtype="float32")
        reproject(A.read(band), ab, src_transform=A.transform, src_crs=A.crs, src_nodata=A.nodata,
                  dst_transform=L.transform, dst_crs=L.crs, dst_nodata=np.nan, resampling=Resampling.nearest)
        in_range = rasterio.features.geometry_mask([geom], cls.shape, L.transform, invert=True)
        shape_px = (L.height, L.width)
    ok = in_range & np.isfinite(ab)
    freq: dict[int, tuple[float, int]] = {}
    for c in np.unique(cls[ok]):
        sel = ok & (cls == c)
        freq[int(c)] = (float(ab[sel].mean()), int(sel.sum()))
    del ab, cls, ok, in_range

    # Augment habitat with classes the species clearly uses.
    big = {c: f for c, (f, n) in freq.items() if n >= MIN_PX}
    best_iucn = max((big[c] for c in iucn_classes if c in big), default=0.0)
    groups = {c // 100 for c in iucn_classes}
    added = sorted(c for c, f in big.items()
                   if c not in iucn_classes and c // 100 in groups and c != URBAN
                   and best_iucn > 0 and f >= ADD_FRACTION * best_iucn)
    habitat_classes = sorted(set(iucn_classes) | set(added))
    if added:
        gen.generate_habitat(code, habitat_fn=str(d / "habitat.tif"), resistance_dict_fn=str(d / "resistance_list.csv"),
                             range_fn=str(rng), refine_list=habitat_classes)
        (d / "resistance_list.csv").unlink(missing_ok=True)
    else:
        (d / "habitat.tif").write_bytes((d / "habitat_iucn.tif").read_bytes())

    # Permeability tables.
    r_eff = dict(resistance)
    for c in added:
        r_eff[c] = 0.0
    r_eff[URBAN] = 1.0
    codes = sorted(set(r_eff) | set(freq))
    hab_f = [big[c] for c in habitat_classes if c in big]
    f_max = max(hab_f) if hab_f and max(hab_f) > 0 else max(big.values(), default=1.0)
    t_iucn = {c: (1.0 - r_eff.get(c, 1.0)) ** PIXEL_KM for c in codes}
    t_st = {c: max(1.0 - r_eff.get(c, 1.0), min(1.0, freq.get(c, (0.0, 0))[0] / f_max)) ** PIXEL_KM for c in codes}
    write_table(d / "transmission_iucn.csv", t_iucn)
    write_table(d / "transmission_st.csv", t_st)
    (d / "transmission.csv").unlink(missing_ok=True)  # no default: experiments name the variant
    with (d / "abundance_by_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["map_code", "pixels_in_range", "mean_abundance", "iucn_resistance", "habitat",
                    "transmission_iucn", "transmission_st"])
        for c in codes:
            fc, n = freq.get(c, (0.0, 0))
            w.writerow([c, n, f"{fc:.6g}", resistance.get(c, 1.0),
                        "iucn" if c in iucn_classes else ("added" if c in added else ""),
                        f"{t_iucn[c]:.6g}", f"{t_st[c]:.6g}"])

    with rasterio.open(d / "habitat.tif") as H, rasterio.open(d / "habitat_iucn.tif") as H0:
        habitat_px, habitat_iucn_px = int((H.read(1) > 0).sum()), int((H0.read(1) > 0).sum())
    a = gen.redlist.assessment(sci)
    meta = {"key": key, "ebird": code, "common": sp["common"], "sci": sp["sci"], "aou": sp["aou"], "group": group,
            "refine_method": refine, "iucn_classes": iucn_classes, "added_classes": added,
            "add_rule": f"same IUCN level-1 group, mean abundance >= {ADD_FRACTION} x best IUCN class, >= {MIN_PX} px in range",
            "iucn_assessment_id": a["assessment_id"], "iucn_year": a["year_published"],
            "st_year": ST_YEAR, "abundance_band": band_name,
            "observation_source": "eBird Status & Trends 3 km abundance (substitute for EBD checklists)",
            "hwi": sp["hwi"], "dispersal_km": sp["dispersal_km"], "dispersal_px": sp["dispersal_px"],
            "grid": {"crs": CRS, "res_m": RES, "bounds": bounds, "shape": shape_px},
            "habitat_px": habitat_px, "habitat_iucn_px": habitat_iucn_px}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{key}: grid {shape_px[0]}x{shape_px[1]}, habitat {habitat_px} px (IUCN only {habitat_iucn_px}), "
          f"added classes {added or 'none'}, refine {refine}, IUCN {meta['iucn_year']}, "
          f"dispersal {sp['dispersal_px']} px", flush=True)


if __name__ == "__main__":
    main()
