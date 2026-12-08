"""Time EcoScape or Omniscape on this machine, on the rasters of ``speed-published``.

One case per call (``efx exp`` runs one step per case). The baselines run in their own
environments, set up once with ``efx env setup ecoscape omniscape``:

* EcoScape: ``envs/ecoscape/setup.sh`` (Python venv with the archive's packages);
* Omniscape: ``envs/omniscape/setup.sh`` (Julia project pinned by ``Manifest.toml``).

Each call appends one tab-separated line to ``results_speed_<method>.tsv`` in the run's ``out/``:
method, species, state, d, setting (device or threads), seconds, extra. The first line of the file
records the versions used.

Usage: ``exp_speed_baselines.py <US-Conform dir> <ecoscape|omniscape> <species:state:d> <setting>``
with setting = mps/cpu (EcoScape) or a thread count (Omniscape). For Omniscape, ``OMNISCAPE_SOLVER``
selects Circuitscape's solver: ``cg+amg`` (the default, as in the published runs) or ``cholmod``.
"""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import rasterio
from rasterio.windows import Window

from ecoqs.out import out_dir, out_path

REPO = Path(__file__).resolve().parents[1]
ENVS = REPO / "envs"
TILE, BATCH, BLOCK = 500, 20, 3  # as in the archive's timings


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def versions(method: str) -> str:
    nice = os.getpriority(os.PRIO_PROCESS, 0)  # os.nice(0) raises EPERM on macOS at nice > 0
    if method == "ecoscape":
        py = ENVS / "ecoscape/.venv/bin/python"
        v = subprocess.run([py, "-c", "import sys, torch; print(sys.version.split()[0], torch.__version__)"],
                           capture_output=True, text=True, check=True).stdout.split()
        lock = ENVS / "ecoscape/requirements.lock"
        return f"ecoscape_connectivity 0.2.3, Python {v[0]}, torch {v[1]}, requirements.lock {sha(lock)}, nice {nice}"
    julia = subprocess.run(["julia", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    manifest = (ENVS / "omniscape/Manifest.toml").read_text()
    omni = re.search(r'\[\[deps\.Omniscape\]\].*?version = "([^"]+)"', manifest, re.S)
    cs = re.search(r'\[\[deps\.Circuitscape\]\].*?version = "([^"]+)"', manifest, re.S)
    return (f"{julia}, Omniscape {omni[1]}, Circuitscape {cs[1]}, Manifest {sha(ENVS / 'omniscape/Manifest.toml')}, "
            f"nice {nice}")


def crop(state_dir: Path, dest: Path, size: int) -> None:
    """The central size x size window of habitat.tif and transmission.tif (Omniscape warm-up)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("habitat.tif", "transmission.tif"):
        with rasterio.open(state_dir / name) as src:
            size_r, size_c = min(size, src.height), min(size, src.width)
            win = Window((src.width - size_c) // 2, (src.height - size_r) // 2, size_c, size_r)
            prof = src.profile | {"height": size_r, "width": size_c,
                                  "transform": src.window_transform(win), "tiled": False}
            prof.pop("blockxsize", None), prof.pop("blockysize", None)
            with rasterio.open(dest / name, "w", **prof) as dst:
                dst.write(src.read(1, window=win), 1)


def main() -> None:
    conform, method, case, setting = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    sp, st, d = case.split(":")
    # EcoScape reads the state directory; Omniscape the archive's Omniscape/ copy of its inputs, which
    # is what the published runs used (and the only copy of transmission.tif for some states).
    state_dir = conform / ("Omniscape" if method == "omniscape" else "") / sp / st
    solver = os.environ.get("OMNISCAPE_SOLVER", "cg+amg")
    tag = "" if method != "omniscape" or solver == "cg+amg" else f"_{solver}"
    work = out_dir() / f"{method}_{sp}_{st}_d{d}_{setting}{tag}"
    work.mkdir(parents=True, exist_ok=True)
    if method == "ecoscape":
        cmd = [ENVS / "ecoscape/.venv/bin/python", "-u", ENVS / "ecoscape/run_ecoscape.py", state_dir, d,
               setting, TILE, BATCH, work / "connectivity.tif"]
    elif method == "omniscape":
        crop(state_dir, work / "warmup_input", 4 * int(d) + 50)
        cmd = ["julia", f"--project={ENVS / 'omniscape'}", "-t", setting, ENVS / "omniscape/run_omniscape.jl",
               state_dir, work / "warmup_input", d, BLOCK, work, solver]
    else:
        sys.exit(f"unknown method {method!r}")
    print("$", " ".join(map(str, cmd)), flush=True)
    res = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    sys.stdout.write(res.stdout[-4000:])
    sys.stderr.write(res.stderr[-4000:])
    if res.returncode:
        sys.exit(res.returncode)
    m = re.search(r"seconds=([\d.]+)", res.stdout)
    extra = re.search(r"(n=\d+|threads=\d+)", res.stdout)
    extra = (extra[1] if extra else "") + (f" solver={solver}" if method == "omniscape" else "")
    table = out_path(f"results_speed_{method}.tsv")
    if not table.exists():
        table.write_text(f"# {versions(method)}\nmethod\tspecies\tstate\td\tsetting\tseconds\textra\n")
    with table.open("a") as f:
        f.write(f"{method}\t{sp}\t{st}\t{d}\t{setting}\t{m[1]}\t{extra.strip()}\n")
    print(f"{method} {sp} {st} d={d} {setting}: {m[1]} s", flush=True)


if __name__ == "__main__":
    main()
