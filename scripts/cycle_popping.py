"""Measure the depth of synchronous cycle popping (note, Problem D).

The killed EcoScape network on an L x L box with uniform permeability: each vertex's
arrow points to the root with probability q (killing), otherwise to a uniformly random
one of its 8 neighbours. A neighbour outside the box also counts as the root. In each
synchronous round, every cycle of the top-arrow functional graph is popped: each vertex
on a cycle draws a fresh arrow. The depth is the number of rounds until no cycle remains.

The script reports, for each (L, d) with q = 1 / d**2, the mean depth, the mean of the
maximum number of pops at a single vertex (a lower bound on the depth), and the mean
number of pops per vertex. Pure Python, standard library only.
"""

import math
import random
import sys

ROOT = -1
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def draw_arrow(v: int, size: int, q: float, rng: random.Random) -> int:
    """Draw a fresh arrow for vertex v: the root with probability q, else a neighbour."""
    if rng.random() < q:
        return ROOT
    row, col = divmod(v, size)
    dr, dc = NEIGHBOURS[rng.randrange(8)]
    r, c = row + dr, col + dc
    if 0 <= r < size and 0 <= c < size:
        return r * size + c
    return ROOT


def find_cycle_vertices(arrows: list[int], rooted: list[bool]) -> list[int]:
    """Return every vertex lying on a cycle of the functional graph.

    Vertices whose path reaches the root are recorded in `rooted`; they never change
    again, because no vertex on a root path lies on a cycle.
    """
    n = len(arrows)
    stamp = [0] * n
    on_cycle: list[int] = []
    for start in range(n):
        if rooted[start] or stamp[start]:
            continue
        path: list[int] = []
        v = start
        mark = start + 1
        while v != ROOT and not rooted[v] and not stamp[v]:
            stamp[v] = mark
            path.append(v)
            v = arrows[v]
        if v == ROOT or (v != ROOT and rooted[v]):
            for u in path:
                rooted[u] = True
        elif stamp[v] == mark:
            # The walk closed a new cycle at v.
            i = path.index(v)
            on_cycle.extend(path[i:])
        # Otherwise the walk ran into a part of the graph explored earlier this round,
        # which already ends in a known cycle or in the root.
    return on_cycle


def popping_depth(size: int, q: float, rng: random.Random) -> tuple[int, int, float]:
    """Run synchronous popping; return (rounds, max pops at a vertex, mean pops)."""
    n = size * size
    arrows = [draw_arrow(v, size, q, rng) for v in range(n)]
    pops = [0] * n
    rooted = [False] * n
    rounds = 0
    while True:
        cycle = find_cycle_vertices(arrows, rooted)
        if not cycle:
            break
        rounds += 1
        for v in cycle:
            arrows[v] = draw_arrow(v, size, q, rng)
            pops[v] += 1
    return rounds, max(pops), sum(pops) / n


def main() -> None:
    """Sweep box sizes and killing scales and print a table."""
    rng = random.Random(20261102)
    sizes = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 32, 64]
    scales = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 4, 8, 16]
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    print("L\td\tdepth\tmaxpops\tmeanpops\tdepth/(lnL*lnd)\tdepth/d")
    for size in sizes:
        for d in scales:
            q = 1.0 / d**2
            results = [popping_depth(size, q, rng) for _ in range(trials)]
            depth = sum(r[0] for r in results) / trials
            maxpops = sum(r[1] for r in results) / trials
            meanpops = sum(r[2] for r in results) / trials
            ratio = depth / (math.log(size) * math.log(d))
            print(f"{size}\t{d}\t{depth:.1f}\t{maxpops:.1f}\t{meanpops:.2f}\t{ratio:.2f}\t{depth / d:.2f}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
