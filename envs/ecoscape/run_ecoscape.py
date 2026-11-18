"""One EcoScape connectivity run, timed exactly as in the reproduction archive's speed test.

Mirrors ``Notebooks/Analysis/Speed_test.ipynb``: n = (2d+1)^2/36 simulations rounded down to a
multiple of the batch size, ``dispersal = border_size = padding_size = d``, the land cover mapped
through ``transmission_refined_1.csv``, no flow output. Runs in envs/ecoscape/.venv (see setup.sh),
launched by scripts/exp_speed_ecoscape.py.

Usage: run_ecoscape.py <state dir> <d> <device> <tile size> <batch size> <output tif>
Prints one line: ``ecoscape n=<n> seconds=<wall time>``.
"""

import sys
import time

from ecoscape_connectivity import compute_connectivity
from ecoscape_connectivity.util import read_transmission_csv


def main() -> None:
    state_dir, d, device, tile, batch, out = sys.argv[1:7]
    d, tile, batch = int(d), int(tile), int(batch)
    n = int((2 * d + 1) ** 2 / 36)
    n = batch * int(n / batch)
    table = read_transmission_csv(f"{state_dir}/transmission_refined_1.csv")
    t0 = time.time()
    compute_connectivity(
        habitat_fn=f"{state_dir}/habitat.tif",
        landcover_fn=f"{state_dir}/terrain.tif",
        connectivity_fn=out,
        permeability_dict=table,
        flow_fn=None,
        batch_size=batch,
        dispersal=d,
        num_simulations=n,
        border_size=d,
        padding_size=d,
        tile_size=tile,
        device=device,
    )
    print(f"ecoscape n={n} seconds={time.time() - t0:.3f}", flush=True)


if __name__ == "__main__":
    main()
