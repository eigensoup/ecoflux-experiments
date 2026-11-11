"""Compute arm B covariates for every species and state, and write them as CSV tables.

Output: ``<out>/<species>/<state>/arm_b_d<d>.csv`` (``arm_m_...`` with ``--mixture``) with one row per eBird grid square and
columns ``visits``, ``visits_in_hab``, ``current`` and ``current_in_hab``.

Usage: ``uv run python exp_arm_b.py <US-Conform root> <out dir> [--scale 1.0] [--only pilwoo/US-NC]``
"""

import argparse
import csv
import time
from pathlib import Path

from ecoqs.arm_b import cell_averages, solve_state, solve_state_certified, solve_state_mixture
from ecoqs.validation import ECOSCAPE_DIR, SPECIES, read_csv

# Dispersal distances in pixels, from the published Omniscape radii (config.ini).
DISPERSAL = {"acowoo": 45.0, "pilwoo": 42.0, "stejay": 22.0}


def main() -> None:
    """Solve every state and write per-cell covariates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply dispersal distance")
    parser.add_argument("--theta", type=float, default=1.0, help="permeability exponent")
    parser.add_argument("--only", default="")
    parser.add_argument("--species", default="", help="comma-separated subset of species")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--mixture", action="store_true",
                        help="average over EcoScape's half-Cauchy dispersal law (prefix arm_m)")
    parser.add_argument("--certified", action="store_true",
                        help="mixed-precision solve with a float64 certificate")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    root, out = Path(args.root).expanduser(), Path(args.out).expanduser()
    chosen = args.species.split(",") if args.species else SPECIES
    for species in chosen:
        d = DISPERSAL[species] * args.scale
        for state_dir in sorted((root / species).glob("US-*")):
            tag = f"{species}/{state_dir.name}"
            if args.only and tag != args.only:
                continue
            start = time.perf_counter()
            if args.skip_existing and (out / species / state_dir.name / (
                    ("arm_m" if args.mixture else "arm_b")
                    + ("" if args.theta == 1.0 else f"_t{args.theta:g}") + f"_d{d:g}.csv")).exists():
                continue
            if args.mixture:
                outputs, habitat, iterations, affine, crs = solve_state_mixture(
                    state_dir, d, theta=args.theta)
                cert = float("nan")
            elif args.certified:
                outputs, habitat, cert, iterations, affine, crs = solve_state_certified(
                    state_dir, d, theta=args.theta)
            else:
                outputs, habitat, iterations, affine, crs = solve_state(
                    state_dir, d, args.device, theta=args.theta)
                cert = float("nan")
            rows = list(read_csv(state_dir / "Output" / ECOSCAPE_DIR / "observations.csv").values())
            cells = cell_averages(rows, outputs, habitat, affine, crs)
            base = "arm_m" if args.mixture else "arm_b"
            prefix = base if args.theta == 1.0 else f"{base}_t{args.theta:g}"
            if args.certified:
                prefix = "cert_" + prefix
            target = out / species / state_dir.name / f"{prefix}_d{d:g}.csv"
            if args.skip_existing and target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            names = ["visits", "visits_in_hab", "current", "current_in_hab"]
            with target.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Square"] + names)
                for square, values in cells.items():
                    writer.writerow([square] + [values[n] for n in names])
            print(f"{tag}\td={d:g}\tshape={habitat.shape}\tcg_iters={iterations}"
                  f"\tcertified={cert:.1e}\ttime={time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
