"""The one-vertex rooting time on Z^2 as a loop-height functional of one killed walk.

By Lemma ``lem:tau-walk``, tau_infty(0) is computed from the eight-neighbour walk on Z^2 killed at
rate q = 1.5/d^2 and its chronological loop erasure, with loop heights
h = 1 + max over the loop of the last height there. Reports the mean and the tail of tau/d, the
overall maximal height H, the walk length T and the number of loops.

Usage: ``uv run python -u exp_loop_height.py``
"""

import numpy as np

STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def sample(q: float, rng) -> tuple[int, int, int, int]:
    best: dict = {}
    path = [(0, 0)]
    pos = {(0, 0): 0}
    T = int(rng.geometric(q)) - 1  # number of non-killing steps
    dirs = rng.integers(0, 8, T)
    loops = 0
    for k in dirs:
        x = path[-1]
        y = (x[0] + STEPS[k][0], x[1] + STEPS[k][1])
        if y in pos:
            i = pos[y]
            h = 1 + max(best.get(z, 0) for z in path[i:])
            for z in path[i:]:
                best[z] = h
            for z in path[i + 1 :]:
                del pos[z]
            del path[i + 1 :]
            loops += 1
        else:
            pos[y] = len(path)
            path.append(y)
    tau = max(best.get(z, 0) for z in path)
    return tau, max(best.values(), default=0), T, loops


def main() -> None:
    rng = np.random.default_rng(17)
    print("d\tn\tE tau/d\tsd/d\tP(tau>d)\tP(tau>2d)\tP(tau>3d)\trate c (P ~ e^{-ct/d})\tE H/d\tE T/d^2\tE loops/T")
    for d, n in ((4, 20000), (8, 10000), (16, 5000), (32, 2000), (64, 800), (128, 300), (256, 120)):
        res = np.array([sample(1.5 / d**2, rng) for _ in range(n)], float)
        t = res[:, 0] / d
        grid = np.linspace(0.5, max(t.max(), 1.0), 25)
        surv = np.array([np.mean(t > g) for g in grid])
        ok = surv > max(5.0 / n, 1e-6)
        rate = -np.polyfit(grid[ok], np.log(surv[ok]), 1)[0] if ok.sum() > 2 else np.nan
        print(f"{d}\t{n}\t{t.mean():.3f}\t{t.std():.3f}\t{np.mean(t > 1):.2e}\t{np.mean(t > 2):.2e}\t{np.mean(t > 3):.2e}\t"
              f"{rate:.2f}\t{res[:, 1].mean() / d:.3f}\t{res[:, 2].mean() / d**2:.3f}\t{(res[:, 3] / np.maximum(res[:, 2], 1)).mean():.3f}",
              flush=True)


if __name__ == "__main__":
    main()
