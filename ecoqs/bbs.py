"""North American Breeding Bird Survey (BBS) routes, stops and counts.

Sources (``efx data fetch bbs bbs-routes``; ``bbs`` below is ``$(efx data path bbs)``):

* ``bbs`` itself (``raw/`` in the older layout): the USGS 2026 release, 1966-2025 (doi:10.5066/P14SNUV4 lineage; ScienceBase item
  6a0b0b0ab66b0188da36aedd): ``Routes.csv`` (start points), ``Weather.csv`` (one row per run,
  with ``RunType``), ``50-StopData/Fifty*.csv`` (counts per species, run and stop).
* ``bbsrtsl020.shp`` in the sibling dataset ``bbs-routes-1999`` (``routes_1999/`` in the older
  layout): route paths from the National Atlas (1999), public domain,
  via Stanford EarthWorks (purl.stanford.edu/vy474dv5024). The BBS office no longer publishes
  route paths. ``RTENO = 1000 * StateNum + Route``.

Stops are not published as points. A route has 50 stops 0.5 mile apart starting at its start
point, so stop ``i`` is placed at arc length ``(i - 1) * 804.67`` m along the path, oriented so
that the path starts at the published start point. Paths whose nearer end lies more than
``MAX_START_KM`` from the published start were probably redrawn after 1999 and are dropped.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapefile

STOP_SPACING_M = 804.67
MAX_START_KM = 3.0
EARTH_R = 6_371_000.0


def _raw(bbs: Path) -> Path:
    """The BBS release files: ``bbs`` itself, or ``bbs/raw`` in the older layout."""
    return bbs / "raw" if (bbs / "raw").is_dir() else bbs


def _routes(bbs: Path) -> Path:
    """The 1999 route paths: ``bbs/routes_1999`` in the older layout, else ``../bbs-routes-1999``."""
    old = bbs / "routes_1999"
    return old if old.is_dir() else bbs.parent / "bbs-routes-1999"


@dataclass
class Route:
    rteno: int
    state: str
    lat: float
    lng: float
    stops: np.ndarray
    """``(50, 2)`` array of (lng, lat); rows are NaN past the end of the path."""
    start_err_km: float


def _metres(lng: np.ndarray, lat: np.ndarray, lat0: float) -> np.ndarray:
    x = np.radians(lng) * EARTH_R * np.cos(np.radians(lat0))
    y = np.radians(lat) * EARTH_R
    return np.column_stack([x, y])


def place_stops(path: np.ndarray, start: tuple[float, float], n: int = 50) -> tuple[np.ndarray, float]:
    """Stops along ``path`` (lng, lat), oriented to begin near ``start``; and the start error."""
    lat0 = float(path[:, 1].mean())
    xy = _metres(path[:, 0], path[:, 1], lat0)
    s0 = _metres(np.array([start[0]]), np.array([start[1]]), lat0)[0]
    d_first, d_last = np.linalg.norm(xy[0] - s0), np.linalg.norm(xy[-1] - s0)
    if d_last < d_first:
        path, xy = path[::-1], xy[::-1]
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.arange(n) * STOP_SPACING_M
    stops = np.full((n, 2), np.nan)
    ok = target <= arc[-1] + 1.0
    stops[ok, 0] = np.interp(target[ok], arc, path[:, 0])
    stops[ok, 1] = np.interp(target[ok], arc, path[:, 1])
    return stops, min(d_first, d_last) / 1000.0


class PolyPath:
    """A polygon ring with an even-odd point-in-polygon test."""

    def __init__(self, pts: np.ndarray) -> None:
        self.x, self.y = pts[:, 0], pts[:, 1]
        self.box = (self.x.min(), self.x.max(), self.y.min(), self.y.max())

    def contains_point(self, pt: tuple[float, float]) -> bool:
        px, py = pt
        if not (self.box[0] <= px <= self.box[1] and self.box[2] <= py <= self.box[3]):
            return False
        x0, y0 = self.x, self.y
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        cross = (y0 > py) != (y1 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
        return bool(np.count_nonzero(cross & (px < xi)) % 2)


def state_polygons(tiger: Path) -> dict[str, list[PolyPath]]:
    r = shapefile.Reader(str(tiger))
    out: dict[str, list[PolyPath]] = {}
    for rec, shp in zip(r.records(), r.shapes()):
        parts = list(shp.parts) + [len(shp.points)]
        pts = np.array(shp.points)
        out[rec["STUSPS"]] = [PolyPath(pts[a:b]) for a, b in zip(parts[:-1], parts[1:])]
    return out


def state_of(polys: dict[str, list[PolyPath]], lng: float, lat: float) -> str | None:
    for st, paths in polys.items():
        if sum(p.contains_point((lng, lat)) for p in paths) % 2:
            return st
    return None


def load_routes(bbs: Path, tiger: Path) -> list[Route]:
    """US routes with a 1999 path that matches the published start point."""
    starts = {}
    with (_raw(bbs) / "Routes.csv").open(encoding="latin-1") as f:
        for row in csv.DictReader(f):
            if row["CountryNum"].strip() != "840":
                continue
            key = 1000 * int(row["StateNum"]) + int(row["Route"])
            starts[key] = (float(row["Longitude"]), float(row["Latitude"]))
    polys = state_polygons(tiger)
    reader = shapefile.Reader(str(_routes(bbs) / "bbsrtsl020"))
    # A route can be stored as several arcs; join arcs of the same route end to end.
    arcs: dict[int, list[np.ndarray]] = {}
    for rec, shp in zip(reader.records(), reader.shapes()):
        arcs.setdefault(int(rec["RTENO"]), []).append(np.array(shp.points))
    routes = []
    for key, pieces in arcs.items():
        if key not in starts:
            continue
        path = _chain(pieces)
        stops, err = place_stops(path, starts[key])
        if err > MAX_START_KM:
            continue
        st = state_of(polys, *starts[key])
        if st is None:
            continue
        routes.append(Route(key, f"US-{st}", starts[key][1], starts[key][0], stops, err))
    return routes


def _chain(pieces: list[np.ndarray]) -> np.ndarray:
    """Greedily join arcs into one polyline by nearest endpoints."""
    path = pieces[0]
    rest = pieces[1:]
    while rest:
        best = None
        for i, p in enumerate(rest):
            for flip_path in (False, True):
                a = path[::-1] if flip_path else path
                for flip_p in (False, True):
                    b = p[::-1] if flip_p else p
                    gap = np.hypot(*(a[-1] - b[0]))
                    if best is None or gap < best[0]:
                        best = (gap, i, a, b)
        _, i, a, b = best
        path = np.vstack([a, b])
        rest.pop(i)
    return path


def load_starts(bbs: Path, countries: tuple[str, ...] = ("840", "124")) -> dict[int, tuple[str, int, float, float]]:
    """Route start points of every route in ``countries``: key -> (country, StateNum, lng, lat).

    StateNum codes are disjoint between the US (840) and Canada (124), so ``1000 * StateNum +
    Route`` is a key across both."""
    out = {}
    with (_raw(bbs) / "Routes.csv").open(encoding="latin-1") as f:
        for row in csv.DictReader(f):
            c = row["CountryNum"].strip()
            if c in countries:
                key = 1000 * int(row["StateNum"]) + int(row["Route"])
                out[key] = (c, int(row["StateNum"]), float(row["Longitude"]), float(row["Latitude"]))
    return out


def runs(bbs: Path, years: tuple[int, int], countries: tuple[str, ...] = ("840",)) -> dict[int, list[int]]:
    """Acceptable runs (RunType 1, primary observer RPID 101) per route: RouteDataIDs."""
    out: dict[int, list[int]] = {}
    with (_raw(bbs) / "Weather.csv").open(encoding="latin-1") as f:
        for row in csv.DictReader(f):
            if row["CountryNum"].strip() not in countries or row["RPID"].strip() != "101":
                continue
            if row["RunType"].strip() != "1" or not years[0] <= int(row["Year"]) <= years[1]:
                continue
            key = 1000 * int(row["StateNum"]) + int(row["Route"])
            out.setdefault(key, []).append(int(row["RouteDataID"]))
    return out


def stop_counts(bbs: Path, aou: int, run_ids: set[int]) -> dict[int, np.ndarray]:
    """Per-run stop counts (length 50) of one species, keyed by RouteDataID."""
    out: dict[int, np.ndarray] = {}
    for f in sorted((_raw(bbs) / "stops" / "50-StopData").glob("Fifty*.csv")):
        with f.open(encoding="latin-1") as fh:
            for row in csv.DictReader(fh):
                if int(row["AOU"]) != aou:
                    continue
                rid = int(row["RouteDataID"])
                if rid in run_ids:
                    out[rid] = np.array([float(row[f"Stop{i}"]) for i in range(1, 51)])
    return out
