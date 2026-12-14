"""Look at rasters from runs and maps in GeoLibre, from the command line.

    efx-view bbs-layers                       # latest run of an experiment (its out/ rasters)
    efx-view bbs-layers/20261118-045443       # a specific run
    efx-view out/m50.distinct.tif m50.tif     # files or directories
    efx-view --maps --match distinct --log    # the maps directory, filtered, log10 colour scale

Each GeoTIFF is converted once to a web-mercator Cloud Optimized GeoTIFF in a cache, with zeros
made transparent (``--keep-zeros`` to show them) and an optional log10 transform. The bundled
GeoLibre app is served from localhost, a page with one layer per raster (the first visible) opens
in the browser, and the process serves the files until Ctrl-C.

Needs the ``viz`` dependency group (``uv run --group viz efx-view ...``) and GDAL's ``gdalwarp``.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

RASTER_SUFFIXES = {".tif", ".tiff"}
CACHE_VERSION = "1"


@dataclass
class Layer:
    source: Path
    label: str
    cog: Path
    vmin: float
    vmax: float
    bounds: tuple[float, float, float, float]  # west, south, east, north (EPSG:4326)


def efx(*args: str) -> str:
    """Run `efx` and return its stdout, or exit with its error."""
    exe = shutil.which("efx")
    if exe is None:
        sys.exit(
            "efx not found on PATH (needed to resolve runs and the maps directory)"
        )
    res = subprocess.run([exe, *args], check=False, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(res.stderr.strip() or f"efx {' '.join(args)} failed")
    return res.stdout.strip()


def data_root() -> Path:
    for line in efx("config", "show").splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "data_root":
            return Path(value.strip()).expanduser()
    return Path.home() / ".cache" / "ecoflux"


def rasters_in(directory: Path) -> list[Path]:
    if (directory / "out").is_dir() and (directory / "run.toml").exists():
        directory = directory / "out"  # a run directory
    return sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in RASTER_SUFFIXES
    )


def resolve(inputs: list[str], maps: bool) -> list[tuple[Path, str]]:
    """(raster, label) pairs; labels are paths relative to what the user named."""
    found: list[tuple[Path, str]] = []
    targets = [(item, item.rstrip("/") + "/") for item in inputs]
    if maps:
        targets.append((efx("maps", "path"), "maps/"))
    for item, prefix in targets:
        p = Path(item).expanduser()
        if not p.exists():
            p = Path(efx("exp", "path", item))  # a run or experiment reference
        if p.is_file():
            found.append((p.resolve(), p.name))
        else:
            base = (
                p / "out" if (p / "out").is_dir() and (p / "run.toml").exists() else p
            )
            found += [
                (r.resolve(), prefix + str(r.relative_to(base))) for r in rasters_in(p)
            ]
    return found


def cache_key(src: Path, log: bool, keep_zeros: bool) -> str:
    st = src.stat()
    raw = f"{CACHE_VERSION}|{src}|{st.st_mtime_ns}|{st.st_size}|{log}|{keep_zeros}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def convert(src: Path, cache: Path, log: bool, keep_zeros: bool) -> Path:
    """Web-mercator COG of `src` (float32, NaN = transparent), cached by path, mtime and options."""
    out = cache / f"{src.stem}-{cache_key(src, log, keep_zeros)}.tif"
    if out.exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        warped = Path(tmp) / "warped.tif"
        res = subprocess.run(
            ["gdalwarp", "-q", "-overwrite", "-t_srs", "EPSG:3857", "-r", "near", "-ot", "Float32",
             "-dstnodata", "nan", "-of", "GTiff", "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE",
             "-co", "NUM_THREADS=ALL_CPUS", "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
             str(src), str(warped)],
            check=False, capture_output=True, text=True,
        )  # fmt: skip
        if (
            res.returncode != 0
        ):  # GDAL's warnings (e.g. ballpark datum shifts) are shown only on failure
            sys.exit(f"gdalwarp failed on {src}:\n{res.stderr}")
        with rasterio.open(warped) as ds:
            a = ds.read(1)
            profile = ds.profile
        if not keep_zeros:
            a[a == 0] = np.nan
        if log:
            with np.errstate(divide="ignore", invalid="ignore"):
                a = np.where(a > 0, np.log10(a), np.nan).astype(np.float32)
        profile.update(driver="COG", dtype="float32", nodata=float("nan"), compress="DEFLATE",
                       predictor=3, overview_resampling="AVERAGE", blocksize=512)  # fmt: skip
        for k in ("tiled", "blockxsize", "blockysize", "interleave"):
            profile.pop(k, None)
        part = out.with_suffix(".part.tif")
        with rasterio.open(part, "w", **profile) as dst:
            dst.write(a, 1)
        part.replace(out)
    return out


LOG_DECADES = 4.0


def summarize(
    cog: Path, log: bool
) -> tuple[float, float, tuple[float, float, float, float]]:
    """Colour range (2nd–98th percentile of valid values, from an overview) and bounds.

    On a log scale the range spans at most `LOG_DECADES` below its top, so that round-off from the
    solver (visits of 1e-30 and the like) does not stretch it."""
    with rasterio.open(cog) as ds:
        scale = max(1, max(ds.width, ds.height) // 2048)
        a = ds.read(
            1,
            out_shape=(ds.height // scale or 1, ds.width // scale or 1),
            resampling=Resampling.nearest,
        )
        bounds = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
    v = a[np.isfinite(a)]
    if v.size == 0:
        return 0.0, 1.0, bounds
    lo, hi = (float(x) for x in np.percentile(v, [2, 98]))
    if log:
        lo = max(lo, hi - LOG_DECADES)
    if not hi > lo:
        lo, hi = float(v.min()), float(v.max())
        if not hi > lo:
            hi = lo + 1.0
    return lo, hi, bounds


def initial_view(layers: list[Layer]) -> tuple[tuple[float, float], float]:
    w = min(l.bounds[0] for l in layers)
    s = min(l.bounds[1] for l in layers)
    e = max(l.bounds[2] for l in layers)
    n = max(l.bounds[3] for l in layers)
    span = max(e - w, (n - s) * 1.6, 1e-6)
    zoom = max(1.0, min(15.0, math.log2(360.0 / span) + 1.3))
    return ((w + e) / 2, (s + n) / 2), zoom


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="efx-view", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "inputs",
        nargs="*",
        help="GeoTIFFs, directories, or run references (bbs-layers[/ID])",
    )
    ap.add_argument(
        "--maps", action="store_true", help="include the efx maps directory"
    )
    ap.add_argument(
        "--match", help="only rasters whose label matches this regular expression"
    )
    ap.add_argument(
        "--max", type=int, default=16, help="at most this many layers (default 16)"
    )
    ap.add_argument(
        "--log",
        action="store_true",
        help="log10 colour scale (non-positive values hidden)",
    )
    ap.add_argument(
        "--keep-zeros",
        action="store_true",
        help="draw zeros instead of leaving them transparent",
    )
    ap.add_argument(
        "--colormap",
        default="viridis",
        help="viridis, magma, turbo, rdylbu, ... (default viridis)",
    )
    ap.add_argument(
        "--range",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        help="fixed colour range for all layers",
    )
    ap.add_argument(
        "--no-open",
        action="store_true",
        help="print the page path instead of opening a browser",
    )
    ap.add_argument(
        "--serve-for",
        type=float,
        help="stop serving after this many seconds (default: until Ctrl-C)",
    )
    args = ap.parse_args(argv)
    if not args.inputs and not args.maps:
        ap.error("give rasters, directories or run references, or --maps")
    if shutil.which("gdalwarp") is None:
        sys.exit("gdalwarp not found (brew install gdal)")

    found = resolve(args.inputs, args.maps)
    if args.match:
        rx = re.compile(args.match)
        found = [(p, label) for p, label in found if rx.search(label)]
    if not found:
        sys.exit("no rasters found")
    if len(found) > args.max:
        print(
            f"{len(found)} rasters; showing the first {args.max} (raise --max or narrow --match)",
            file=sys.stderr,
        )
        found = found[: args.max]

    cache = data_root() / "cache" / "view"
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(4, len(found))) as pool:
        cogs = list(
            pool.map(lambda f: convert(f[0], cache, args.log, args.keep_zeros), found)
        )
    layers = []
    for (src, label), cog in zip(found, cogs):
        lo, hi, bounds = summarize(cog, args.log)
        if args.range:
            lo, hi = args.range
        layers.append(Layer(src, label, cog, lo, hi, bounds))
    print(
        f"prepared {len(layers)} raster(s) in {time.time() - t0:.1f} s (cache {cache})",
        file=sys.stderr,
    )

    from geolibre import Map  # imported late: starting the app server is the slow part

    center, zoom = initial_view(layers)
    m = Map(center=center, zoom=zoom, app_layout="full")
    scale = " (log10)" if args.log else ""
    for i, layer in enumerate(layers):
        lid = m.add_cog(str(layer.cog), name=layer.label + scale, colormap=args.colormap,
                        rescale=[[layer.vmin, layer.vmax]])  # fmt: skip
        if i > 0:
            m.set_layer_visibility(lid, False)
        print(
            f"  {layer.label}{scale}: colour range [{layer.vmin:.4g}, {layer.vmax:.4g}]",
            file=sys.stderr,
        )
    first = layers[0]
    m.add_colorbar(
        colormap=args.colormap,
        vmin=first.vmin,
        vmax=first.vmax,
        label=first.label + scale,
    )

    page = cache / f"view-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.html"
    m.to_html(str(page), title="efx-view: " + first.label, app_url=m._app_url)
    url = page.as_uri()
    print(
        f"page {page}\nserving the app at {m._app_url}; Ctrl-C to stop", file=sys.stderr
    )
    if not args.no_open:
        webbrowser.open(url)
    try:
        if args.serve_for is not None:
            time.sleep(args.serve_for)
        else:
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
