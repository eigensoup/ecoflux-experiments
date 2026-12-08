"""ecoflux solve time and iterations on synthetic landscapes, over map size and dispersal distance.

For the scaling figure: time should grow linearly in the number of pixels, and iterations like
(l/2) ln(2/eps) on these open landscapes (Theorem thm:sweeps). Uses ``ecoflux bench`` (median of
``REPEATS`` runs per point) on each backend.

Usage: ``uv run python exp_speed_synthetic.py``; prints a TSV table.
"""

import os
import re
import statistics
import subprocess

from ecoqs.out import progress

SIZES = [int(s) for s in os.environ.get("SIZES", "1024,2048,4096,8192,12288").split(",")]
DS = [float(d) for d in os.environ.get("DS", "2,4,8,16,32,64,128").split(",")]
BACKENDS = os.environ.get("BACKENDS", "metal,cpu").split(",")
REPEATS = os.environ.get("REPEATS", "3")
RUN = re.compile(r"(\d+) iterations, ([\d.]+) s")


def main() -> None:
    print(f"# {subprocess.run(['ecoflux', '--version'], capture_output=True, text=True).stdout.strip()}, "
          f"median of {REPEATS} runs")
    print("backend\tsize\tpixels\td\titerations\tseconds\tns_per_pixel_iteration")
    # The full grid on both backends: iterations level off near 55 on these open landscapes, so the
    # largest CPU point (12288^2, d = 128) takes about 15 s, and the whole table a few minutes.
    pts = [(b, n, d) for b in BACKENDS for n in SIZES for d in DS]
    for i, (b, n, d) in enumerate(pts):
        out = subprocess.run(["ecoflux", "bench", "--size", str(n), "-d", str(d), "--backend", b,
                              "--repeats", REPEATS], capture_output=True, text=True)
        runs = RUN.findall(out.stdout + out.stderr)
        if not runs:
            print(f"{b}\t{n}\t{n * n}\t{d:g}\tfailed\t\t{(out.stdout + out.stderr).strip()[-200:]}", flush=True)
            continue
        it = int(runs[0][0])
        t = statistics.median(float(s) for _, s in runs)
        print(f"{b}\t{n}\t{n * n}\t{d:g}\t{it}\t{t:.4f}\t{1e9 * t / (n * n * it):.3f}", flush=True)
        progress(i + 1, len(pts), f"{b} {n} d={d:g}")


if __name__ == "__main__":
    main()
