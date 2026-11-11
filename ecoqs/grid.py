"""One landscape grid across several states, built from EcoScape's own source layers.

EcoScape builds one raster per state (``ecoscape_layers``, notebook ``GenerateLayers``): the IUCN
composite land cover of Jung et al. is warped by nearest neighbour onto Web Mercator, over the
state's bounding box plus 100 km, at ``300 / cos(lat)`` m so pixels are about 300 m on the ground.
Habitat is land cover in classes 100-109 (forest), plus 308 for Acorn Woodpecker, inside the first
feature of the ``range`` layer of the eBird range map.

Here the same rule is applied on a single grid: an equal-area projection (default Albers,
EPSG:5070) at 300 m over the union of a species' states plus the same padding. The only change is
the grid.

* ``build_layers``: land cover and habitat on a target grid (any CRS, transform, shape);
* ``union_grid``: the single grid for a list of states;
* ``state_grid``: EcoScape's per-state Mercator grid, for the reproduction check.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import shapefile
import shapely.wkb
from affine import Affine
from rasterio import features
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject, transform, transform_bounds, transform_geom
from rasterio.windows import from_bounds

PADDING = 100_000.0
FOREST = list(range(100, 110))
HABITAT_CODES = {"acowoo": FOREST + [308], "stejay": FOREST, "pilwoo": FOREST}
STATES = {
    "acowoo": ["AZ", "CA", "OR", "NV", "NM"],
    "stejay": ["AZ", "CA", "UT", "CO", "OR", "MT", "ID", "WY", "NV", "NM", "WA"],
}
ALBERS = CRS.from_epsg(5070)


@dataclass
class Grid:
    crs: CRS
    transform: Affine
    shape: tuple[int, int]


def read_range(gpkg: Path) -> dict:
    """First feature of the ``range`` layer, as a GeoJSON-like geometry in EPSG:4326."""
    con = sqlite3.connect(gpkg)
    col = con.execute("select column_name from gpkg_geometry_columns where table_name='range'").fetchone()[0]
    blob = con.execute(f"select {col} from range order by rowid limit 1").fetchone()[0]
    con.close()
    # GeoPackage binary: 'GP', version, flags, srs_id (4 bytes), envelope, then WKB.
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 0x07]
    geom = shapely.wkb.loads(bytes(blob[8 + env:]))
    return shapely.geometry.mapping(geom)


def state_shapes(tiger: Path) -> dict[str, dict]:
    """State geometries (EPSG:4269, treated as 4326) keyed by postal code."""
    r = shapefile.Reader(str(tiger))
    fields = [f[0] for f in r.fields[1:]]
    k = fields.index("STUSPS")
    return {rec[k]: shp.__geo_interface__ for rec, shp in zip(r.records(), r.shapes())}


def union_grid(tiger: Path, states: list[str], crs: CRS = ALBERS, res: float = 300.0,
               padding: float = PADDING) -> Grid:
    """Bounding box of the union of ``states`` in ``crs``, padded, at ``res`` metres."""
    shapes = state_shapes(tiger)
    boxes = [features.bounds(transform_geom("EPSG:4326", crs, shapes[s])) for s in states]
    left = min(b[0] for b in boxes) - padding
    bottom = min(b[1] for b in boxes) - padding
    right = max(b[2] for b in boxes) + padding
    top = max(b[3] for b in boxes) + padding
    w, h = int(np.ceil((right - left) / res)), int(np.ceil((top - bottom) / res))
    return Grid(crs, Affine(res, 0, left, 0, -res, top), (h, w))


def state_grid(path: Path) -> Grid:
    """The grid of a published per-state raster."""
    with rasterio.open(path) as s:
        return Grid(s.crs, s.transform, s.shape)


def build_layers(grid: Grid, landcover: Path, range_gpkg: Path, codes: list[int], range_geom: dict | None = None,
                 exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Land cover (nearest neighbour) and habitat on ``grid``; ``range_geom`` (in ``grid.crs``)
    skips re-reading and re-projecting the range map.

    ``exact=False`` warps with GDAL, as EcoScape did. GDAL approximates the coordinate transform
    over the requested extent, so a pixel's value can depend on the extent (0.4% of pixels differ
    between two windows around the same tile). ``exact=True`` projects every pixel centre exactly
    and takes the source pixel containing it, so each pixel's value depends only on the pixel and
    tiles agree on their overlaps."""
    h, w = grid.shape
    left, top = grid.transform.c, grid.transform.f
    right, bottom = left + w * grid.transform.a, top + h * grid.transform.e
    terrain = np.zeros(grid.shape, dtype=np.uint16)
    with rasterio.open(landcover) as src:
        b = transform_bounds(grid.crs, src.crs, left, bottom, right, top, densify_pts=101)
        pad = 10 * src.res[0]
        win = from_bounds(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad, src.transform)
        win = win.round_offsets().round_lengths()
        data = src.read(1, window=win)
        if exact:
            terrain = _exact_nearest(grid, data, src.window_transform(win), src.crs, src.nodata)
        else:
            reproject(data, terrain, src_transform=src.window_transform(win), src_crs=src.crs,
                      src_nodata=src.nodata, dst_transform=grid.transform, dst_crs=grid.crs,
                      dst_nodata=0, resampling=Resampling.nearest)
    geom = range_geom if range_geom is not None else transform_geom("EPSG:4326", grid.crs, read_range(range_gpkg))
    inside = features.geometry_mask([geom], out_shape=grid.shape, transform=grid.transform,
                                    invert=True)
    habitat = np.isin(terrain, codes) & inside
    return terrain, habitat.astype(np.uint8)


def _exact_nearest(grid: Grid, data: np.ndarray, src_transform: Affine, src_crs, nodata) -> np.ndarray:
    """Nearest-neighbour resampling by exact projection of each pixel centre, in row blocks."""
    h, w = grid.shape
    out = np.zeros(grid.shape, dtype=np.uint16)
    inv = ~src_transform
    cols = np.arange(w) + 0.5
    step = max(1, 2_000_000 // w)
    for r0 in range(0, h, step):
        rows = np.arange(r0, min(r0 + step, h)) + 0.5
        cc, rr = np.meshgrid(cols, rows)
        x, y = grid.transform * (cc.ravel(), rr.ravel())
        lon, lat = transform(grid.crs, src_crs, x, y)
        sc, sr = inv * (np.asarray(lon), np.asarray(lat))
        sc, sr = np.floor(sc).astype(np.int64), np.floor(sr).astype(np.int64)
        ok = (sr >= 0) & (sr < data.shape[0]) & (sc >= 0) & (sc < data.shape[1])
        v = np.zeros(sc.shape, dtype=np.uint16)
        v[ok] = data[sr[ok], sc[ok]]
        if nodata is not None:
            v[v == nodata] = 0
        out[r0:r0 + len(rows)] = v.reshape(len(rows), w)
    return out


def write(path: Path, a: np.ndarray, grid: Grid) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                       dtype=a.dtype, crs=grid.crs, transform=grid.transform,
                       compress="lzw") as dst:
        dst.write(a, 1)
