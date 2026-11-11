"""Arm W: exact windowed cumulative current (note, Definition ``def:cc``) at the observation cells.

``CC(v)`` depends only on the targets within ``r`` of ``v``, so only the habitat targets within
``r + 1`` pixels of an observation cell's 3 x 3 window are solved. The result is exact at the
observation cells. Radii are the published Omniscape radii (``DISPERSAL``).

Output: ``<out>/<species>/<state>/arm_w_r<r>.csv`` with columns ``wcc`` and ``wcc_in_hab``,
averaged over the 3 x 3 pixels of each cell as in arm B.

Usage: ``uv run python exp_windowed_arm.py <US-Conform root> <out dir> [species] [workers]``
"""

import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from rasterio.warp import transform

from ecoqs.arm_b import cell_averages, load_state
from ecoqs.omniscape import window_current
from ecoqs.validation import ECOSCAPE_DIR, read_csv

DISPERSAL = {"acowoo": 45, "pilwoo": 42, "stejay": 22}
CHUNK = 20000
_cache: dict[str, tuple] = {}


def observation_mask(state_dir: Path, shape, affine, crs) -> tuple[np.ndarray, list]:
    rows = list(read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv").values())
    xs, ys = transform("EPSG:4326", crs, [float(q["lng"]) for q in rows],
                       [float(q["lat"]) for q in rows])
    mask = np.zeros(shape, dtype=bool)
    inv = ~affine
    for x, y in zip(xs, ys):
        c, rw = inv * (x, y)
        i, j = int(np.floor(rw)), int(np.floor(c))
        if 1 <= i < shape[0] - 1 and 1 <= j < shape[1] - 1:
            mask[i - 1:i + 2, j - 1:j + 2] = True
    return mask, rows


def state_data(state_dir: str, r: int):
    if state_dir not in _cache:
        p, h, affine, crs = load_state(Path(state_dir))
        hab = (h > 0) * 1.0
        mask, _ = observation_mask(Path(state_dir), p.shape, affine, crs)
        _cache.clear()
        _cache[state_dir] = (p, hab, np.flatnonzero(mask))
    return _cache[state_dir]


def work(task: tuple[str, int, np.ndarray]) -> tuple[str, np.ndarray]:
    """Solve a chunk of targets; return the summed node current on the observation pixels."""
    state_dir, r, targets = task
    p, hab, obs = state_data(state_dir, r)
    acc = np.zeros(p.size)
    for tr, tc in targets:
        flat, node, _ = window_current(p, hab, (int(tr), int(tc)), r)
        acc[flat] += node
    return state_dir, acc[obs]


def main() -> None:
    root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    species = sys.argv[3] if len(sys.argv) > 3 else "stejay"
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    r = DISPERSAL[species]
    yy, xx = np.mgrid[-r - 1:r + 2, -r - 1:r + 2]
    disc = yy ** 2 + xx ** 2 <= (r + 1) ** 2
    tasks, meta = [], {}
    for sd in sorted((root / species).glob("US-*")):
        p, h, affine, crs = load_state(sd)
        mask, rows = observation_mask(sd, p.shape, affine, crs)
        region = ndi.binary_dilation(mask, structure=disc)
        targets = np.argwhere(region & (h > 0) & (p > 0))
        meta[str(sd)] = (p.shape, h, affine, crs, rows, mask, len(targets))
        for k in range(0, len(targets), CHUNK):
            tasks.append((str(sd), r, targets[k:k + CHUNK]))
        print(f"{sd.name}: {len(targets)} targets", flush=True)
    tasks.sort(key=lambda t: t[0])  # keep each worker's cache warm
    sums = {key: 0.0 for key in meta}
    start = time.perf_counter()
    with Pool(workers) as pool:
        for i, (key, part) in enumerate(pool.imap_unordered(work, tasks)):
            sums[key] = sums[key] + part
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(tasks)} chunks, {time.perf_counter() - start:.0f}s",
                      flush=True)
    for key, (shape, h, affine, crs, rows, mask, n) in meta.items():
        cc = np.zeros(shape[0] * shape[1])
        cc[np.flatnonzero(mask)] = sums[key]
        cells = cell_averages(rows, {"wcc": cc.reshape(shape)}, h, affine, crs)
        target = out / species / Path(key).name / f"arm_w_r{r}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Square", "wcc", "wcc_in_hab"])
            for square, values in cells.items():
                writer.writerow([square, values["wcc"], values["wcc_in_hab"]])
        print(f"{Path(key).name}: {n} windows -> {target}", flush=True)
    print(f"total {time.perf_counter() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
