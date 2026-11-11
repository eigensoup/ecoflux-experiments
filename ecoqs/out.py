"""Where experiment outputs go, and how a run reports progress.

`efx exp run` sets ``ECOFLUX_OUT`` (the run's ``out/`` directory, also the working directory) and
``ECOFLUX_RUN`` (the run directory). Run by hand, outputs go to the current directory and progress
is not recorded.
"""

import os
import time
from pathlib import Path


def out_dir() -> Path:
    """The directory results are written to."""
    d = Path(os.environ.get("ECOFLUX_OUT", "."))
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_path(name: str) -> Path:
    """Path of the result file ``name``."""
    return out_dir() / name


def progress(done: int, total: int, message: str = "") -> None:
    """Record ``done`` of ``total`` units of work; ``efx exp show`` displays it."""
    run = os.environ.get("ECOFLUX_RUN")
    if not run:
        return
    p = Path(run) / "progress"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(f"{done} {total} {int(time.time())} {message}\n")
    tmp.replace(p)
