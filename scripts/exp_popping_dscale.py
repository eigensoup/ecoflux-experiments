"""Is the depth linear in d, or d log d? Box of side 4d (open box), many trials at large d.

Usage: ``uv run python -u exp_popping_dscale.py``
"""
import numpy as np

from exp_popping_scaling import run


def main() -> None:
    rng = np.random.default_rng(29)
    print("d\ttrials\tE D/d\tse\tE D/(d ln d)")
    for d, trials in ((8, 2000), (16, 1000), (32, 400), (64, 200), (128, 100), (256, 40)):
        D = np.array([run(4 * d, 1.5 / d**2, rng)[0] for _ in range(trials)], float) / d
        print(f"{d}\t{trials}\t{D.mean():.3f}\t{D.std() / np.sqrt(trials):.3f}\t{D.mean() / np.log(d):.3f}", flush=True)


if __name__ == "__main__":
    main()
