"""Depth of synchronous cycle popping on structured landscapes (note, Problem D).

Two semantics for impassable pixels (permeability 0):

* ``absorb``: the killed EcoScape walk (Definition `def:walk`). An arrow picks one of the 8
  neighbours uniformly; picking an impassable pixel or leaving the box is a death (root).
  Corridors therefore kill walkers that step sideways.
* ``reflect``: an Omniscape-style network on the passable pixels only. An arrow points to the
  root with probability q, and otherwise to a uniformly random passable neighbour, so walkers
  are confined to corridors without being killed by the walls.

Landscapes:

* ``open``: an L x L box with every pixel passable.
* ``strip``: a corridor of width ``w`` and length L.
* ``blocks``: two (L/3) x (L/3) habitat blocks joined by a corridor of width ``w``.

For each setting the script prints the mean depth and the round by which half of the
vertices are rooted, which tests the "advancing front" heuristic. Standard library only.
"""

import random
import sys

ROOT = -1
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def landscape(kind: str, size: int, width: int) -> tuple[int, int, set[tuple[int, int]]]:
    """Return the box dimensions and the set of passable pixels."""
    if kind == "open":
        return size, size, {(r, c) for r in range(size) for c in range(size)}
    if kind == "strip":
        return width, size, {(r, c) for r in range(width) for c in range(size)}
    if kind == "blocks":
        b = size // 3
        rows = b
        cells = {(r, c) for r in range(b) for c in range(b)}
        cells |= {(r, c) for r in range(b) for c in range(size - b, size)}
        mid = b // 2
        cells |= {(r, c) for r in range(mid - width // 2, mid - width // 2 + width)
                  for c in range(b, size - b)}
        return rows, size, cells
    raise ValueError(kind)


def build_arrow_law(rows: int, cols: int, cells: set[tuple[int, int]], q: float,
                    mode: str) -> tuple[list[tuple[int, int]], list[list[int]], list[float]]:
    """Index the passable pixels; return them, their neighbour lists and root probabilities."""
    index = {cell: i for i, cell in enumerate(sorted(cells))}
    order = sorted(cells)
    neighbours: list[list[int]] = []
    root_prob: list[float] = []
    for (r, c) in order:
        inside = [index[(r + dr, c + dc)] for dr, dc in STEPS if (r + dr, c + dc) in index]
        neighbours.append(inside)
        if mode == "absorb":
            # Each of the 8 directions has mass (1 - q) / 8; non-passable directions die.
            root_prob.append(1.0 - (1.0 - q) * len(inside) / 8.0)
        else:
            root_prob.append(q if inside else 1.0)
    return order, neighbours, root_prob


def draw(v: int, neighbours: list[list[int]], root_prob: list[float],
         rng: random.Random) -> int:
    """Draw a fresh arrow for vertex v."""
    if rng.random() < root_prob[v] or not neighbours[v]:
        return ROOT
    return rng.choice(neighbours[v])


def popping(neighbours: list[list[int]], root_prob: list[float],
            rng: random.Random) -> tuple[int, int]:
    """Run synchronous popping; return (depth, round when half the vertices are rooted)."""
    n = len(neighbours)
    arrows = [draw(v, neighbours, root_prob, rng) for v in range(n)]
    rooted = [False] * n
    rounds = 0
    half_round = -1
    while True:
        stamp = [0] * n
        on_cycle: list[int] = []
        for start in range(n):
            if rooted[start] or stamp[start]:
                continue
            path: list[int] = []
            v = start
            while v != ROOT and not rooted[v] and not stamp[v]:
                stamp[v] = start + 1
                path.append(v)
                v = arrows[v]
            if v == ROOT or rooted[v]:
                for u in path:
                    rooted[u] = True
            elif stamp[v] == start + 1:
                on_cycle.extend(path[path.index(v):])
        if half_round < 0 and 2 * sum(rooted) >= n:
            half_round = rounds
        if not on_cycle:
            break
        rounds += 1
        for v in on_cycle:
            arrows[v] = draw(v, neighbours, root_prob, rng)
    return rounds, half_round


def main() -> None:
    """Sweep killing scales for one landscape and semantics."""
    kind = sys.argv[1]
    mode = sys.argv[2]
    size = int(sys.argv[3])
    width = int(sys.argv[4])
    scales = [int(a) for a in sys.argv[5].split(",")]
    trials = int(sys.argv[6])
    rng = random.Random(20261102)
    rows, cols, cells = landscape(kind, size, width)
    print(f"# {kind} mode={mode} L={size} w={width} vertices={len(cells)}")
    print("d\tdepth\thalf_rooted_round\tdepth/d")
    for d in scales:
        q = 1.0 / d**2
        _, neighbours, root_prob = build_arrow_law(rows, cols, cells, q, mode)
        runs = [popping(neighbours, root_prob, rng) for _ in range(trials)]
        depth = sum(r[0] for r in runs) / trials
        half = sum(r[1] for r in runs) / trials
        print(f"{d}\t{depth:.1f}\t{half:.1f}\t{depth / d:.2f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
