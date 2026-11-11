"""Growth of the maximal loop height H(T) of the eight-neighbour walk on Z^2 run for T steps.

If H(T) ~ c sqrt(T), the one-vertex tail lives on scale d (T ~ d^2); a drift in H/sqrt(T) means a
correction. Records H at checkpoints of one long walk per sample.

Usage: ``uv run python -u exp_loop_height_T.py``
"""

import numpy as np

from exp_loop_height import STEPS

CHECK = [10**3, 4 * 10**3, 16 * 10**3, 64 * 10**3, 256 * 10**3, 1024 * 10**3, 4096 * 10**3]


def heights(T: int, rng) -> list[int]:
    best: dict = {}
    path = [(0, 0)]
    pos = {(0, 0): 0}
    H = 0
    out = []
    ci = 0
    dirs = rng.integers(0, 8, T)
    for n, k in enumerate(dirs, 1):
        x = path[-1]
        y = (x[0] + STEPS[k][0], x[1] + STEPS[k][1])
        if y in pos:
            i = pos[y]
            h = 1 + max(best.get(z, 0) for z in path[i:])
            H = max(H, h)
            for z in path[i:]:
                best[z] = h
            for z in path[i + 1 :]:
                del pos[z]
            del path[i + 1 :]
        else:
            pos[y] = len(path)
            path.append(y)
        if ci < len(CHECK) and n == CHECK[ci]:
            out.append(H)
            ci += 1
    return out


def main() -> None:
    rng = np.random.default_rng(23)
    for T, n in ((CHECK[4], 200), (CHECK[6], 24)):
        Hs = np.array([heights(T, rng) for _ in range(n)], float)
        print(f"walks of length {T}, {n} samples")
        for j, t in enumerate(CHECK[: Hs.shape[1]]):
            h = Hs[:, j]
            print(f"  T = {t:>8d}: E H = {h.mean():8.1f}   E H/sqrt(T) = {h.mean() / np.sqrt(t):.3f}   "
                  f"E H/(sqrt(T) ln T) = {h.mean() / (np.sqrt(t) * np.log(t)):.4f}   sd/mean = {h.std() / h.mean():.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
