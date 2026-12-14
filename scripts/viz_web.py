"""Browser-ready layers and summaries for the visualization app (``ecoflux-viz``).

Usage: ``viz_web.py <viz root> <layers dir> <experiment C out dir> <web root> [--compare=<dir>,...] [--regions=<region>,...] [species,...]``.

Reads map directories ``<viz root>/<species>/<region>/`` (state tiles from ``viz_tiles.py``) and
``<viz root>/<species>/`` (whole-range maps from ``exp_viz_export.py``, region ``range``), each with
``manifest.json``, ``inputs/`` and one subdirectory per method. ``--compare`` (or ``BBS_COMPARE_DIRS``;
comma-separated run ``out/`` directories) is searched for the head-to-head BBS results of ``bbs-compare``
(``results_compare_<sp>.txt``) and ``ecoscape-new`` (``results_ecoscape_new_<sp>.txt``).

The methods report different quantities (EcoScape: repopulation; Omniscape: cumulative current;
ecoflux: expected visits), so raw values are not comparable across methods. Each map is put on a
common, unit-free scale: its **percentile rank** within a domain shared by all methods.

* ``occ`` (habitat connectivity), domain = habitat pixels (EcoScape reports repopulation only there):
  ecoflux ``q psi`` (visits rescaled so open habitat scores ~1), the tuned ecoflux pick, EcoScape
  ``repopulation`` (and its seed-2 rerun when present), Omniscape ``cum_currmap``.
* ``flow`` (movement through the landscape), domain = all pixels with land-cover data: ecoflux node
  current, EcoScape flow (``gradient``), Omniscape ``cum_currmap``.

Both domains are restricted to EcoScape's output footprint (EcoScape trims a border: 4d in our runs,
100 px in the published archive), so every method is ranked on the same pixels. Percentiles are among
the domain's non-zero pixels; a value <= 0 (no current, unreached) gets percentile 0 rather than a
tied middle rank; rank correlations use the pixels where at least one map is non-zero.

Each layer is a 2-band uint8 GeoTIFF in Web Mercator (long side at most ``MAX_SIDE`` px, block averages
of the native grid): band 1 = percentile (1-255; 1 = value <= 0; 0 = outside the domain), band 2 = log10
of the raw value scaled between the 0.5 and 99.5 percentiles of the domain (1-255; 0 = <= 0);
``habitat.tif`` has one band (the occupancy domain). Output:
``<web root>/maps/<species>/<region>/{meta.json, *.tif}`` and ``<web root>/index.json``.
"""

import csv
import json
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform as warp_xy
from scipy.stats import rankdata, spearmanr

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
MAX_SIDE = int(os.environ.get("MAX_SIDE", "3072"))
SAMPLE = 2_000_000  # pixels for correlations
MAIN = ("ecoflux", "ecoscape", "omniscape")

LAYERS = {  # (comparison, map): (file, scale)
    ("occ", "ecoflux"): ("ecoflux/psi.tif", "q"),
    ("occ", "pick"): ("ecoflux/pick.tif", "q_pick"),
    ("occ", "ecoscape"): ("ecoscape/repopulation.tif", None),
    ("occ", "ecoscape2"): ("ecoscape/repopulation_seed2.tif", None),
    ("occ", "omniscape"): ("omniscape/cum_currmap.tif", None),
    ("occ", "observed"): ("eBird Status & Trends breeding abundance, 3 km (layers/<sp>/abundance_3km.tif)", None),
    ("flow", "ecoflux"): ("ecoflux/current.tif", None),
    ("flow", "ecoscape"): ("ecoscape/flow.tif", None),
    ("flow", "omniscape"): ("omniscape/cum_currmap.tif", None),
}


def read(path: Path):
    with rasterio.open(path) as s:
        a = s.read(1).astype(np.float32)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        return a, s.transform, s.crs


def aligned(path: Path, aff, shape) -> np.ndarray:
    """``path`` on the input grid (same resolution; NaN where it has no pixels, e.g. EcoScape's trimmed border)."""
    a, a_aff, _ = read(path)
    if a.shape == tuple(shape) and a_aff.almost_equals(aff):
        return a
    if not np.isclose(a_aff.a, aff.a, rtol=1e-6):
        raise ValueError(f"{path}: resolution {a_aff.a} differs from the input grid's {aff.a}")
    out = np.full(shape, np.nan, np.float32)
    c0, r0 = ~aff * (a_aff.c, a_aff.f)
    r0, c0 = int(round(r0)), int(round(c0))
    rs = slice(max(r0, 0), min(r0 + a.shape[0], shape[0]))
    cs = slice(max(c0, 0), min(c0 + a.shape[1], shape[1]))
    out[rs, cs] = a[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0]
    return out


def observed(layers: Path, sp: str, aff, crs, shape) -> np.ndarray | None:
    """eBird Status & Trends relative abundance (3 km) resampled onto the map grid (bilinear), or None.
    It is a model of where birds are, fitted to eBird checklists, so it is the observational reference
    for every map; its 3 km cells are smoother than the maps."""
    f = layers / sp / "abundance_3km.tif"
    if not f.exists():
        return None
    out = np.full(shape, np.nan, np.float32)
    with rasterio.open(f) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=aff, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def abundance_cells(layers: Path, sp: str):
    """eBird Status & Trends abundance on its own 3 km grid: (values, transform, crs), or None."""
    f = layers / sp / "abundance_3km.tif"
    if not f.exists():
        return None
    with rasterio.open(f) as s:
        return s.read(1).astype(np.float32), s.transform, s.crs


def to_cells(a: np.ndarray, aff, crs, cells) -> np.ndarray:
    """Mean of ``a`` over each 3 km abundance cell (NaN pixels ignored)."""
    A, c_aff, c_crs = cells
    out = np.full(A.shape, np.nan, np.float32)
    reproject(a.astype(np.float32), out, src_transform=aff, src_crs=crs, src_nodata=np.nan,
              dst_transform=c_aff, dst_crs=c_crs, dst_nodata=np.nan, resampling=Resampling.average)
    return out


def observed_stats(cells, cell_maps: dict) -> dict:
    """Spearman correlation of each map (averaged over 3 km cells, non-habitat counted as 0) with eBird
    abundance, over cells with some habitat, next to habitat fraction alone as the baseline. This is the
    scale eBird resolves; pixel by pixel inside habitat the 3 km surface carries no information."""
    A = cells[0]
    ok = np.isfinite(A) & np.all([np.isfinite(v) for v in cell_maps.values()], axis=0) & (cell_maps["habitat fraction"] > 0)
    if ok.sum() < 30:
        return {}
    return {"cells": int(ok.sum()), "cell_km": 3,
            "rho": {k: float(spearmanr(v[ok], A[ok])[0]) for k, v in cell_maps.items()}}


def to_web(a: np.ndarray, aff, crs, grid):
    """Block-average ``a`` (NaN = no data) onto the Web Mercator grid."""
    dst_aff, w, h = grid
    out = np.full((h, w), np.nan, np.float32)
    reproject(a, out, src_transform=aff, src_crs=crs, dst_transform=dst_aff, dst_crs="EPSG:3857",
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
    return out


def encode(x: np.ndarray) -> np.ndarray:
    """[0, 1] -> 1..255, NaN -> 0."""
    out = np.zeros(x.shape, np.uint8)
    ok = np.isfinite(x)
    out[ok] = 1 + np.clip(np.round(x[ok] * 254), 0, 254).astype(np.uint8)
    return out


def layer_tif(path: Path, grid, *bands: np.ndarray) -> None:
    """Browser layer: a georeferenced uint8 GeoTIFF (Web Mercator), one band per array (deflate)."""
    dst_aff, w, h = grid
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=len(bands), dtype="uint8",
                           crs="EPSG:3857", transform=dst_aff, compress="deflate", predictor=2, zlevel=9,
                           interleave="pixel") as dst:
            dst.write(np.stack(bands))


def exp_c(c_out: Path, sp: str) -> dict:
    """Experiment C (whole range, 600 m): held-out gains over effort only (nats), per period and arm."""
    files = sorted(c_out.glob(f"results_layers_{sp}_600m*.txt"))  # "_wide" runs add a tag to the name
    if not files:
        return {}
    text = files[0].read_text()
    res, period = {}, None
    for line in text.splitlines():
        m = re.match(r"\s+(P\d) \((\d+), (\d+)\), (\w+) response: (\d+) routes, detections on (\d+)", line)
        if m:
            period = f"{m[1]} {m[4]}"
            res[period] = {"years": [int(m[2]), int(m[3])], "routes": int(m[5]), "detections": int(m[6]), "arms": {}}
            continue
        m = re.match(r"\s{4}(\S.*?)\s+([+-][\d.]+)\s+beats effort (\d+)/10\s+D2 ([-\d.]+)\s+rho ([-\d.]+)\s+AUC ([\d.]+)", line)
        if m and period:
            res[period]["arms"][m[1]] = {"gain": float(m[2]), "D2": float(m[4]), "rho": float(m[5]), "AUC": float(m[6])}
        elif not line.strip():
            period = None
    m = re.search(r"frozen: network net (\w+) t([\d.]+) d([\d.]+), habitat amount ha d([\d.]+)", text)
    if m:
        res["frozen"] = {"table": m[1], "theta": float(m[2]), "d_px_300m": float(m[3]), "ha_d_px_300m": float(m[4])}
    return res


ARM = re.compile(r"^  (\S.*?)\s{2,}([+-][\d.]+) \(([+-][\d.]+)\)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"
                 r"(?:\(reference\)|([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\](\*)?)")


def head_to_head(dirs: list[Path], sp: str) -> dict:
    """``bbs-compare`` / ``ecoscape-new`` results: per period, each arm's held-out dLL over effort only
    and its difference from EcoScape with the 95% block-bootstrap interval, on the states' BBS routes."""
    for d in dirs:
        for name in (f"results_ecoscape_new_{sp}.txt", f"results_compare_{sp}.txt"):
            f = d / name
            if not f.exists():
                continue
            text = f.read_text()
            head = text.splitlines()[0].lstrip("# ")
            res, period = {"file": str(f), "header": head, "periods": {}}, None
            for line in text.splitlines():
                m = re.match(r"## \S+ (P\d) \((\d+), (\d+)\): (\d+) routes, detections on (\d+)", line)
                if m:
                    period = m[1]
                    res["periods"][period] = {"years": [int(m[2]), int(m[3])], "routes": int(m[4]),
                                              "detections": int(m[5]), "arms": {}}
                    continue
                m = ARM.match(line)
                if m and period:
                    arm = {"dLL": float(m[2]), "D2": float(m[5]), "rho": float(m[6])}
                    if m[8]:
                        arm |= {"vs_ecoscape": float(m[8]), "ci": [float(m[9]), float(m[10])], "excludes_0": bool(m[11])}
                    res["periods"][period]["arms"][m[1]] = arm
                elif line.startswith("# summary"):
                    period = None
            return res
    return {}


def routes(layers: Path, sp: str, bbox) -> list:
    """BBS routes (mean birds per run per period) inside ``bbox`` = (w, s, e, n)."""
    f = layers / sp / "bbs_cov_600m.csv"
    if not f.exists():
        return []
    w, s, e, n = bbox
    out = []
    with f.open() as fh:
        for r in csv.DictReader(fh):
            lat, lng = float(r["lat"]), float(r["lng"])
            if not (w <= lng <= e and s <= lat <= n):
                continue
            row = {"id": int(r["route"]), "lat": round(lat, 5), "lng": round(lng, 5)}
            for p in ("P1", "P2"):
                k = float(r[f"runs_{p}"] or 0)
                row[p] = round(float(r[f"y_{p}_route"]) / k, 3) if k > 0 and r[f"y_{p}_route"] else None
            out.append(row)
    return out


def lonlat_box(rows, cols, aff, crs):
    xs, ys = [], []
    for rr, cc in ((rows[0], cols[0]), (rows[0], cols[1]), (rows[1], cols[0]), (rows[1], cols[1])):
        x, y = aff * (cc, rr)
        xs.append(x), ys.append(y)
    lo, la = warp_xy(crs, "EPSG:4326", xs, ys)
    return [[round(min(lo), 5), round(min(la), 5)], [round(max(lo), 5), round(max(la), 5)]]


def build_map(td: Path, sp: str, region: str, layers: Path, out: Path) -> dict | None:
    man = json.loads((td / "manifest.json").read_text())
    have = {k: td / f for k, (f, _) in LAYERS.items() if k[1] != "observed" and (td / f).exists()}
    if ("occ", "ecoflux") not in have:
        return None
    out.mkdir(parents=True, exist_ok=True)
    hab, aff, crs = read(td / "inputs/habitat.tif")
    obs = observed(layers, sp, aff, crs, hab.shape)
    if obs is not None:
        have[("occ", "observed")] = None
    cells = abundance_cells(layers, sp)
    terrain, _, _ = read(td / "inputs/terrain.tif")
    H, W = hab.shape
    # Shared domain: EcoScape's output footprint (it trims a border), else a 4d border.
    if ("occ", "ecoscape") in have:
        inside = np.isfinite(aligned(have[("occ", "ecoscape")], aff, (H, W)))
        border = None
    else:
        border = int(4 * man["d_px"])
        inside = np.zeros((H, W), bool)
        inside[border:H - border, border:W - border] = True
    dom = {"occ": (hab > 0) & inside, "flow": np.isfinite(terrain) & (terrain > 0) & inside}
    cell_maps = {"habitat fraction": to_cells(np.where(inside, (hab > 0).astype(np.float32), np.nan), aff, crs, cells)} if cells else {}
    del terrain
    # Ground resolution (Web Mercator pixels shrink by cos(lat) on the ground).
    full_box = lonlat_box((0, H), (0, W), aff, crs)
    lat_c = (full_box[0][1] + full_box[1][1]) / 2
    ground_res = abs(aff.a) * (np.cos(np.radians(lat_c)) if crs.to_epsg() == 3857 else 1.0)

    l, b = aff * (0, H)
    r_, t = aff * (W, 0)
    dst_aff, w, h = calculate_default_transform(crs, "EPSG:3857", W, H, left=l, bottom=b, right=r_, top=t)
    f = max(w, h) / MAX_SIDE
    if f > 1:
        w, h = int(np.ceil(w / f)), int(np.ceil(h / f))
        dst_aff = dst_aff * rasterio.Affine.scale(f)
    grid = (dst_aff, w, h)
    x0, y0 = dst_aff * (0, 0)
    x1, y1 = dst_aff * (w, h)
    lons, lats = warp_xy("EPSG:3857", "EPSG:4326", [x0, x1, x1, x0], [y0, y0, y1, y1])
    corners = [[round(a, 6), round(c, 6)] for a, c in zip(lons, lats)]  # TL, TR, BR, BL
    rr, cc = np.nonzero(dom["occ"])
    focus = lonlat_box((rr.min(), rr.max() + 1), (cc.min(), cc.max() + 1), aff, crs) if rr.size else None

    pick = man.get("pick") or {}
    d_pick = pick.get("d_px") or (pick["d_px_300m"] / man["coarsen"] if pick.get("d_px_300m") else None)
    q = {"q": 1.5 / man["d_px"] ** 2, "q_pick": 1.5 / d_pick**2 if d_pick else None}
    layers_meta, ranks = {}, {}
    for (cmp_, m), path in have.items():
        a = obs if m == "observed" else aligned(path, aff, (H, W))
        scale = LAYERS[(cmp_, m)][1]
        if scale:
            a *= q[scale]
        d = dom[cmp_]
        if cells and cmp_ == "occ" and m != "observed":
            cell_maps[m] = to_cells(np.where(inside, np.where(hab > 0, np.nan_to_num(a), 0.0), np.nan), aff, crs, cells)
        v = np.nan_to_num(a[d], nan=0.0)
        rk = np.zeros(v.size, np.float32)  # percentile among non-zero pixels; zero = "none"
        nz = v > 0
        if nz.any():
            rk[nz] = rankdata(v[nz], method="average") / nz.sum()
        pos = v[nz]
        lo, hi = np.percentile(np.log10(pos), [0.5, 99.5]) if pos.size else (0.0, 1.0)
        lo = max(lo, hi - 8)  # ignore numerical dust more than 8 decades below the top
        hi = hi if hi > lo else lo + 1
        full = np.full(a.shape, np.nan, np.float32)
        full[d] = rk
        R = encode(to_web(full, aff, crs, grid))
        full[:] = np.nan
        with np.errstate(divide="ignore"):
            full[d] = np.where(nz, (np.log10(np.maximum(v, 1e-30)) - lo) / (hi - lo), np.nan)
        G = encode(to_web(full, aff, crs, grid))
        G[R == 0] = 0
        layer_tif(out / f"{cmp_}_{m}.tif", grid, R, G)
        layers_meta[f"{cmp_}_{m}"] = {"file": f"{cmp_}_{m}.tif", "source": LAYERS[(cmp_, m)][0],
                                      "log10_range": [float(lo), float(hi)], "zero_frac": float((~nz).mean()),
                                      "quantiles": [float(x) for x in np.quantile(v, [0.01, 0.5, 0.99])]}
        ranks[(cmp_, m)] = rk
        del a, full

    rng = np.random.default_rng(0)
    stats = {}
    for cmp_ in ("occ", "flow"):
        ms = [m for (c, m) in LAYERS if c == cmp_ and (c, m) in ranks and m != "observed"]
        live = np.flatnonzero(np.any([ranks[(cmp_, m)] > 0 for m in ms], axis=0)) if ms else np.array([], int)
        sel = rng.choice(live, size=min(live.size, SAMPLE), replace=False) if live.size else live
        s = {}
        for i, a in enumerate(ms):
            for b_ in ms[i + 1:]:
                ra, rb = ranks[(cmp_, a)], ranks[(cmp_, b_)]
                ta, tb = ra > 0.9, rb > 0.9
                s[f"{a}|{b_}"] = {"spearman": float(np.corrcoef(ra[sel], rb[sel])[0, 1]) if sel.size > 2 else None,
                                  "top10_jaccard": float((ta & tb).sum() / max((ta | tb).sum(), 1))}
        main = [m for m in MAIN if m in ms]
        if len(main) == 3:
            tops = [ranks[(cmp_, m)] > 0.9 for m in main]
            s["top10_all3_frac"] = float((tops[0] & tops[1] & tops[2]).sum() / max(tops[0].sum(), 1))
        stats[cmp_] = {"domain_px": int(dom[cmp_].sum()), "nonzero_px": int(live.size), "pairs": s}

    if cells:
        stats["observed"] = observed_stats(cells, cell_maps)
    hab_web = to_web(np.where(dom["occ"], 1.0, np.nan).astype(np.float32), aff, crs, grid)
    layer_tif(out / "habitat.tif", grid, encode(hab_web))

    bbox = (full_box[0][0], full_box[0][1], full_box[1][0], full_box[1][1])
    meta = {"species": sp, "region": region, "source": man.get("source", "range"),
            "source_label": man.get("source_label", "whole-range export"),
            "common": man["common"], "sci": man["sci"], "group": man["group"], "hwi": float(man["hwi"]),
            "d_px": man["d_px"], "res_m": round(float(ground_res)), "d_km": round(man["d_px"] * ground_res / 1000, 2),
            "pick": man.get("pick"), "grid": man.get("grid") or man.get("inputs"), "runs": man.get("runs"),
            "story": man.get("story"),
            "image": {"width": w, "height": h, "corners": corners, "focus": focus, "border_px": border},
            "layers": layers_meta, "stats": stats, "routes": routes(layers, sp, bbox),
            "maps_present": sorted({m for (_, m) in have})}
    (out / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    return meta


def map_dirs(root: Path):
    """(directory, species, region) for every map under ``root``."""
    for sd in sorted(p for p in root.iterdir() if p.is_dir()):
        if (sd / "manifest.json").exists():
            yield sd, sd.name, "range"
        for td in sorted(p for p in sd.iterdir() if p.is_dir() and (p / "manifest.json").exists()):
            yield td, sd.name, td.name


def main() -> None:
    root, layers, c_out, web = (Path(a).expanduser() for a in sys.argv[1:5])
    rest = sys.argv[5:]
    compare = next((a.split("=", 1)[1] for a in rest if a.startswith("--compare=")), os.environ.get("BBS_COMPARE_DIRS", ""))
    compare_dirs = [Path(p).expanduser() for p in compare.split(",") if p]
    only = next((a.split(",") for a in rest if not a.startswith("--")), None)
    # --regions=range,US-OR: build only these regions (others keep their existing layers and index entries)
    regions_only = next((a.split("=", 1)[1].split(",") for a in rest if a.startswith("--regions=")), None)
    web.mkdir(parents=True, exist_ok=True)
    idx_path = web / "index.json"
    index = {s["species"]: s for s in json.loads(idx_path.read_text())["species"]} if idx_path.exists() else {}
    for td, sp, region in map_dirs(root):
        if (only and sp not in only) or (regions_only and region not in regions_only):
            continue
        meta = build_map(td, sp, region, layers, web / "maps" / sp / region)
        if meta is None:
            print(f"{sp}/{region}: no ecoflux map; skipped", flush=True)
            continue
        entry = index.get(sp) or {k: meta[k] for k in ("species", "common", "sci", "group", "hwi")}
        regions = {r["region"]: r for r in entry.get("regions", [])}
        regions[region] = {"region": region, "source": meta["source"], "maps_present": meta["maps_present"],
                           "d_km": meta["d_km"], "res_m": meta["res_m"],
                           "spearman_occ": {k: v["spearman"] for k, v in meta["stats"]["occ"]["pairs"].items()
                                            if isinstance(v, dict)},
                           "observed_rho": meta["stats"].get("observed", {}).get("rho")}
        entry["regions"] = sorted(regions.values(), key=lambda r: (r["region"] != "range", r["region"]))
        index[sp] = entry
        print(f"{sp}/{region}: {meta['image']['width']}x{meta['image']['height']}, maps {meta['maps_present']}", flush=True)
    # Species-level BBS evidence (shared by all regions of a species).
    for sp, entry in index.items():
        bbs = {"exp_c": exp_c(c_out, sp), "head_to_head": head_to_head(compare_dirs, sp)}
        (web / "maps" / sp).mkdir(parents=True, exist_ok=True)
        (web / "maps" / sp / "bbs.json").write_text(json.dumps(bbs, separators=(",", ":")))
        gains = {}
        for key in ("P1 route", "P2 route"):
            arms = bbs["exp_c"].get(key, {}).get("arms", {})
            if "network" in arms and "habitat fraction" in arms:
                gains[key] = round(arms["network"]["gain"] - arms["habitat fraction"]["gain"], 1)
        entry["net_minus_fraction"] = gains
        h2h = {}
        for p, per in bbs["head_to_head"].get("periods", {}).items():
            arm = per["arms"].get("network default")
            if arm and "vs_ecoscape" in arm:
                h2h[p] = {"diff": arm["vs_ecoscape"], "ci": arm["ci"], "sig": arm["excludes_0"]}
        entry["ecoflux_minus_ecoscape"] = h2h
    idx_path.write_text(json.dumps({"species": sorted(index.values(), key=lambda s: s["common"])}, indent=1))


if __name__ == "__main__":
    main()
