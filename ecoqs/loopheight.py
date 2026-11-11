"""The rooting time of one vertex as a functional of one random walk.

Run Wilson's walk from ``v`` on the arrow stacks: at its ``k``-th visit to ``x`` it uses arrow
``k`` of ``x``; when it closes a loop of the current loop-erased path, the loop is popped. Give
each popped loop the height ``h = 1 + max_{x in loop} best[x]``, where ``best[x]`` is the height of
the last loop through ``x`` (``0`` if none), then set ``best[x] = h`` on the loop. Then (note,
Lemma ``lem:tau-walk``)

    tau(v) = max_{x on the final loop-erased path} best[x],

the round at which synchronous popping roots ``v``.
"""

import numpy as np

from .popping import DIRS8, Stacks


def walk_tau(st: Stacks, p: np.ndarray, q: float, v: int, with_stats: bool = False):
    size = st.size
    n = size * size
    used = {}
    best = {}
    path = [v]
    pos = {v: 0}
    loops = 0
    steps = 0
    while True:
        x = path[-1]
        k = used.get(x, 0)
        used[x] = k + 1
        d = st.dir[k, x]
        r, c = x // size + DIRS8[d, 0], x % size + DIRS8[d, 1]
        steps += 1
        if not (0 <= r < size and 0 <= c < size) or st.v[k, x] >= (1.0 - q) * p[r, c]:
            break  # root arrow: the loop-erased path is final
        y = int(r * size + c)
        if y in pos:  # close a loop: y ... x
            i = pos[y]
            loop = path[i:]
            h = 1 + max(best.get(z, 0) for z in loop)
            for z in loop:
                best[z] = h
            for z in path[i + 1 :]:
                del pos[z]
            del path[i + 1 :]
            loops += 1
        else:
            pos[y] = len(path)
            path.append(y)
    tau = max(best.get(z, 0) for z in path)
    if with_stats:
        return tau, steps, loops, len(path), max(best.values(), default=0)
    return tau
