"""Time to solution on the ecoscape-new state tiles: EcoScape (paper configuration) vs ecoflux.

The accuracy comparison (``ecoscape-new``) scores EcoScape's paper configuration (half-Cauchy
dispersal, 1000 simulations, border 4d) against the killed network on 30 state tiles. This times
both on a subset of those tiles with the same inputs (``habitat.tif``, ``terrain.tif`` through
``transmission_refined_1.csv``, theta = 1, d = int(HWI dispersal)):

* EcoScape 0.2.3, ``envs/ecoscape/run_ecoscape_paper.py`` on ``mps``, ``ES_REPEATS`` runs (default 1:
  each is minutes);
* ecoflux ``solve`` on Metal and on the CPU at each CG tolerance in ``RTOLS``, median of ``REPEATS``
  after one warm-up. rtol 1e-6 is the CLI default; looser tolerances are the accuracy knob, scored
  on BBS by ``ecoscape-rtol``.

Meant for a quiet machine at normal priority with fixed resources (Metal / mps on the GPU; CPU
threads fixed by ``RAYON_NUM_THREADS``). Records the load average before each case.

Usage: ``exp_speed_tiles.py <tiles root> <species:ST:d,...>``. Writes results_speed_tiles.tsv.
"""

import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import rasterio

from ecoqs.out import out_dir, out_path, progress

ENV = Path(__file__).resolve().parents[1] / "envs" / "ecoscape"
RTOLS = os.environ.get("RTOLS", "1e-6,1e-4,1e-3,1e-2").split(",")
REPEATS = int(os.environ.get("REPEATS", "3"))
ES_REPEATS = int(os.environ.get("ES_REPEATS", "1"))
LINE = re.compile(r"(\d+) iterations, relative residual ([\d.e+-]+); read ([\d.]+) s, solve ([\d.]+) s")


def ecoflux(sd: Path, d: str, backend: str, rtol: str, out: Path) -> tuple[int, float]:
    cmd = ["ecoflux", "solve", "--habitat", sd / "habitat.tif", "--terrain", sd / "terrain.tif",
           "--table", sd / "transmission_refined_1.csv", "--theta", "1", "-d", d, "--backend", backend,
           "--rtol", rtol, "-o", out]
    res = subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True)
    m = LINE.search(res.stdout + res.stderr)
    if not m:
        sys.exit(f"cannot parse ecoflux output: {res.stdout + res.stderr!r}")
    return int(m[1]), float(m[4])


def ecoscape(sd: Path, d: str, out: Path) -> float:
    cmd = [ENV / ".venv/bin/python", "-u", ENV / "run_ecoscape_paper.py", sd / "habitat.tif", sd / "terrain.tif",
           sd / "transmission_refined_1.csv", d, "mps", out]
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if res.returncode:
        sys.exit(f"EcoScape failed on {sd}: {res.stderr[-2000:]}")
    return float(res.stdout.rsplit("seconds=", 1)[1].split()[0])


def main() -> None:
    tiles, cases = Path(sys.argv[1]), sys.argv[2].split(",")
    version = subprocess.run(["ecoflux", "--version"], capture_output=True, text=True).stdout.strip()
    table = out_path("results_speed_tiles.tsv")
    table.write_text(f"# {version}; RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', 'default')}; "
                     f"ecoflux median of {REPEATS} after a warm-up; EcoScape {ES_REPEATS} run(s), paper configuration\n"
                     "species\tstate\td\tpixels\tload1\tmethod\tsetting\trtol\titerations\tseconds\n")
    work = out_dir() / "rasters"
    work.mkdir(exist_ok=True)
    total, done = len(cases), 0
    for case in cases:
        sp, st, d = case.split(":")
        sd = tiles / sp / f"US-{st}"
        with rasterio.open(sd / "habitat.tif") as s:
            px = s.width * s.height
        load = os.getloadavg()[0]
        rows = []
        for be in ("metal", "cpu"):
            for rtol in RTOLS:
                out = work / f"ecoflux_{sp}_{st}_{be}_{rtol}.tif"
                ecoflux(sd, d, be, rtol, out)  # warm-up
                runs = [ecoflux(sd, d, be, rtol, out) for _ in range(REPEATS)]
                rows.append(("ecoflux", be, rtol, runs[0][0], statistics.median(r[1] for r in runs)))
        for i in range(ES_REPEATS):
            rows.append(("ecoscape", "mps", "", 1000, ecoscape(sd, d, work / f"ecoscape_{sp}_{st}_{i}.tif")))
        with table.open("a") as f:
            for m, be, rtol, it, sec in rows:
                f.write(f"{sp}\t{st}\t{d}\t{px}\t{load:.2f}\t{m}\t{be}\t{rtol}\t{it}\t{sec:.3f}\n")
        es = statistics.median([r[4] for r in rows if r[0] == "ecoscape"] or [float("nan")])
        best = {r[2]: r[4] for r in rows if r[1] == "metal"}
        print(f"{sp} US-{st} ({px / 1e6:.1f}M px, d {d}, load {load:.1f}): EcoScape {es:.0f} s; ecoflux Metal "
              + ", ".join(f"rtol {k} {v:.2f} s ({es / v:.0f}x)" for k, v in best.items()), flush=True)
        done += 1
        progress(done, total, case)


if __name__ == "__main__":
    main()
