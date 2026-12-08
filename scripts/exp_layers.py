"""Build EcoScape-style input layers for one species (see envs/ecoscape/make_layers.py).

Runs make_layers.py in the EcoScape environment (envs/ecoscape/.venv, which has ecoscape_layers
and GDAL), so that this experiment is recorded by ``efx exp`` like the others. Layers are a cache
shared between runs, written to ``<out>/<key>/``; the run's ``out/`` keeps the log and a copy of
``meta.json``.

Usage: ``exp_layers.py <species.csv> <key> <IUCN land cover tif> <out dir>``
"""

import shutil
import subprocess
import sys
from pathlib import Path

from ecoqs.out import out_path

ENV = Path(__file__).resolve().parents[1] / "envs" / "ecoscape"


def main() -> None:
    species_csv, key, landcover, out = sys.argv[1:5]
    r = subprocess.run([str(ENV / ".venv/bin/python"), "-u", str(ENV / "make_layers.py"), species_csv, key,
                        landcover, out])
    if r.returncode:
        sys.exit(r.returncode)
    shutil.copy(Path(out) / key / "meta.json", out_path(f"meta_{key}.json"))


if __name__ == "__main__":
    main()
