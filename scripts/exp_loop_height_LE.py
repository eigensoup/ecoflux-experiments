"""Loop heights against the loop-erased path (note, Conjecture ``conj:height-le``).

1. For the eight-neighbour walk on Z^2 run for T steps: the maximal loop height H, the longest
   loop-erased path Lambda = max_{n <= T} |gamma_n| (edges), and the largest visit count K.
2. Adversarial check of H <= K * Lambda on short walks confined to tiny boxes (four- and
   eight-neighbour steps), where K is large and Lambda small.

Usage: ``uv run python -u exp_loop_height_LE.py``
"""

import numpy as np

STEPS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
STEPS4 = [(0, 1), (0, -1), (1, 0), (-1, 0)]


def stats(seq):
    best: dict = {}
    path = [(0, 0)]
    pos = {(0, 0): 0}
    visits = {(0, 0): 1}
    lam = H = 0
    for y in seq:
        visits[y] = visits.get(y, 0) + 1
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
        lam = max(lam, len(path) - 1)
    return H, lam, max(visits.values())


def free_walk(T, rng):
    x, out = (0, 0), []
    for k in rng.integers(0, 8, T):
        x = (x[0] + STEPS8[k][0], x[1] + STEPS8[k][1])
        out.append(x)
    return out


def boxed_walk(T, R, steps, rng):
    x, out = (0, 0), []
    for _ in range(T):
        while True:
            dx, dy = steps[rng.integers(0, len(steps))]
            y = (x[0] + dx, x[1] + dy)
            if max(abs(y[0]), abs(y[1])) <= R:
                break
        out.append(y)
        x = y
    return out


def main() -> None:
    rng = np.random.default_rng(31)
    print("[1] free walks: T, samples, E H, E Lambda, E H/Lambda, E K, E H/(K Lambda)")
    for T, n in ((10**3, 200), (10**4, 100), (10**5, 40), (10**6, 8)):
        r = np.array([stats(free_walk(T, rng)) for _ in range(n)], float)
        print(f"    {T}\t{n}\t{r[:, 0].mean():.1f}\t{r[:, 1].mean():.1f}\t{(r[:, 0] / r[:, 1]).mean():.3f}\t"
              f"{r[:, 2].mean():.1f}\t{(r[:, 0] / (r[:, 2] * r[:, 1])).mean():.4f}", flush=True)
    worst, ex, count = 0.0, None, 0
    for trial in range(100000):
        R = int(rng.integers(1, 6))
        T = int(rng.integers(5, 250))
        steps = STEPS8 if trial % 2 else STEPS4
        H, lam, K = stats(boxed_walk(T, R, steps, rng))
        if lam > 0:
            count += 1
            if H / (K * lam) > worst:
                worst, ex = H / (K * lam), (H, K, lam, R, T, len(steps))
    print(f"[2] {count} confined walks: max H/(K Lambda) = {worst:.3f} at (H, K, Lambda, R, T, neighbours) = {ex}")


if __name__ == "__main__":
    main()
