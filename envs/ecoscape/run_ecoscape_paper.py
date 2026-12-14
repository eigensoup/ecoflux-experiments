"""One EcoScape connectivity run with the configuration of the paper's accuracy results.

Mirrors ``Notebooks/Computation/Connectivity_US_Conform.ipynb``, run ``Cv4`` (distance 1, Cauchy,
permeability on, 1000 simulations), whose ``repopulation.tif`` is the published raster scored in
the paper:

* dispersal = half_cauchy(d, 4 d) (median d pixels, truncated at 4 d);
* border_size = 4 d, padding_size = 0, tile_size = 1000, batch_size = 25, num_simulations = 1000;
* land cover mapped through the transmission table, permeability_scaling = 1, no flow output.

The archive used d = 45 (acowoo), 22 (stejay), 42 (pilwoo) pixels, int() of the HWI dispersal.

Usage: run_ecoscape_paper.py <habitat tif> <terrain tif> <transmission csv> <d> <device> <output tif> [seed] [flow tif]
A seed of ``-`` means unseeded. With ``flow tif``, EcoScape also writes its flow (gradient) raster there; the
repopulation computation is unchanged, but EcoScape then keeps the autograd graph of every propagation step
(memory ~ tile^2 x batch x 4d), so flow runs usually need ``ECOSCAPE_TILE`` / ``ECOSCAPE_BATCH`` (defaults 1000
and 25, the paper's) set lower; the number of simulations stays 1000.
Prints one line: ``ecoscape-paper d=<d> seconds=<wall time>``.
"""

import os
import sys
import time

import numpy as np
from ecoscape_connectivity import compute_connectivity, half_cauchy
from ecoscape_connectivity.util import read_transmission_csv


def main() -> None:
    habitat, terrain, table, d, device, out = sys.argv[1:7]
    seed = int(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] != "-" else None
    flow = sys.argv[8] if len(sys.argv) > 8 else None
    d = int(d)
    if seed is not None:  # half_cauchy samples with np.random; the library seeds torch from random_seed
        np.random.seed(seed)
    t0 = time.time()
    compute_connectivity(
        habitat_fn=habitat,
        landcover_fn=terrain,
        connectivity_fn=out,
        permeability_dict=read_transmission_csv(table),
        permeability_scaling=1,
        flow_fn=flow,
        batch_size=int(os.environ.get("ECOSCAPE_BATCH", "25")),
        dispersal=half_cauchy(d, 4 * d),
        num_simulations=1000,
        border_size=4 * d,
        padding_size=0,
        tile_size=int(os.environ.get("ECOSCAPE_TILE", "1000")),
        random_seed=seed,
        device=device,
    )
    print(f"ecoscape-paper d={d} seconds={time.time() - t0:.3f}", flush=True)


if __name__ == "__main__":
    main()
