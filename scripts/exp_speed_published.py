"""Wall-clock speed of ecoflux against EcoScape's and Omniscape's published timings.

The EcoScape reproduction archive (``results/Speed_data.md``) times EcoScape and Omniscape on two
state rasters at three dispersal distances. This runs ecoflux on the same inputs (``terrain.tif``
through ``transmission_refined_1.csv``, theta = 1, ``habitat.tif``) on each backend, ``REPEATS``
times, and prints the median solve time next to the published numbers.

Caveats, stated in the output: the published numbers are other machines (EcoScape on an
unspecified Mac and on an A100; Omniscape with 16 threads, block size 3), and each method computes
its own quantity, so this compares the cost of producing each method's map, not identical outputs.

Usage: ``uv run python exp_speed_published.py <US-Conform dir>``
"""

import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from ecoqs.out import out_path, progress

# (species, state, d, EcoScape Mac big tiles, EcoScape Mac 500 tiles, EcoScape A100 500 tiles,
#  Omniscape 16 threads 3x3 blocks), seconds, from Speed_data.md. Omniscape's 0.5x/1x/2x are the
# radius scales of the d = 1x run. None: not reported.
PUBLISHED = [
    ("acowoo", "US-CA", 22.5, 5.45, 2.64, 2.42, 53.85),
    ("acowoo", "US-CA", 45, 45.95, 26.69, 13.13, 226.46),
    ("acowoo", "US-CA", 90, 419.35, 323.58, 127.59, 1484.07),
    ("pilwoo", "US-NC", 21, 1.83, 1.62, 1.48, 171.05),
    ("pilwoo", "US-NC", 42, 15.87, 16.26, 7.38, 331.61),
    ("pilwoo", "US-NC", 84, 120.38, 169.42, 64.92, 3951.53),
]
BACKENDS = ["metal", "cpu"]
REPEATS = int(os.environ.get("REPEATS", "3"))
RTOLS = os.environ.get("RTOLS", "1e-6").split(",")  # CG relative-residual tolerances (the accuracy knob)
LINE = re.compile(r"(\d+) iterations, relative residual ([\d.e+-]+); read ([\d.]+) s, solve ([\d.]+) s")


def solve(conform: Path, sp: str, st: str, d: float, backend: str, rtol: str = "1e-6") -> tuple[int, float, float]:
    """One ecoflux solve; returns (iterations, relative residual, solve seconds)."""
    s = conform / sp / st
    out = out_path(f"visits_{sp}_{st}_d{d}_{backend}.tif")
    cmd = ["ecoflux", "solve", "--habitat", s / "habitat.tif", "--terrain", s / "terrain.tif",
           "--table", s / "transmission_refined_1.csv", "--theta", "1", "-d", str(d),
           "--backend", backend, "--rtol", rtol, "-o", out]
    text = subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True)
    text = text.stdout + text.stderr
    m = LINE.search(text)
    if not m:
        sys.exit(f"cannot parse ecoflux output: {text!r}")
    return int(m[1]), float(m[2]), float(m[4])


def main() -> None:
    conform = Path(sys.argv[1])
    version = subprocess.run(["ecoflux", "--version"], capture_output=True, text=True).stdout.strip()
    devices = subprocess.run(["ecoflux", "devices"], capture_output=True, text=True).stdout.strip()
    print(f"# {version}; devices: {devices.replace(chr(10), '; ')}")
    print(f"# median of {REPEATS} solves (after one warm-up), theta = 1, tolerances {', '.join(RTOLS)}; "
          f"RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS', 'default')}")
    print("# published: EcoScape Mac (big tiles / 500 tiles), EcoScape A100, Omniscape 16 threads")
    print("species state     d   rtol   iters  metal_s  cpu_s | ecoscape_mac  ecoscape_mac500  "
          "ecoscape_a100  omniscape | x vs A100  x vs omniscape")
    total, done = len(PUBLISHED) * len(BACKENDS) * len(RTOLS), 0
    for (sp, st, d, mac, mac500, a100, omni), rtol in ((c, r) for c in PUBLISHED for r in RTOLS):
        t, iters = {}, None
        for be in BACKENDS:
            solve(conform, sp, st, d, be, rtol)  # warm-up (Metal pipeline compile, file cache)
            runs = [solve(conform, sp, st, d, be, rtol) for _ in range(REPEATS)]
            iters = runs[0][0]
            t[be] = statistics.median(r[2] for r in runs)
            done += 1
            progress(done, total, f"{sp} {st} d={d} rtol {rtol} {be}")
        print(f"{sp:7} {st:6} {d:5} {rtol:>6} {iters:6} {t['metal']:8.2f} {t['cpu']:6.2f} | "
              f"{mac:12.2f} {mac500:16.2f} {a100:14.2f} {omni:10.2f} | "
              f"{a100 / t['metal']:9.0f} {omni / t['metal']:15.0f}", flush=True)


if __name__ == "__main__":
    main()
