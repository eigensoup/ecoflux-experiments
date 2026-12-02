"""E2: recolonisation across a gap. Two n x n habitat patches side by side, separated by w matrix
pixels. At patch A's facing edge, centre and far edge we record the distinct visitors S (all
sources), S_ext (sources outside patch A only, i.e. arrivals from patch B) and the lower bound
1 - exp(-S_ext) on the probability that some walker from B arrives, for the steering model
(Approach 1, g = 4/d^2) and for ecoflux (q = 1.5/d^2).

Usage: exp_two_patches.py [sizes] [gaps] [ds]   (env MATRIX_R, MATRIX_P)
"""

import os
import sys
import time

import numpy as np

from ecoqs import dispersal as dv
from ecoqs.out import out_path, progress

SIZES = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "8,16").split(",")]
GAPS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8,16,32,64").split(",")]
DS = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,20,50").split(",")]
MATRIX_R = [float(x) for x in os.environ.get("MATRIX_R", "10,100,10000").split(",")]
MATRIX_P = [float(x) for x in os.environ.get("MATRIX_P", "0.5,0.1,0.01").split(",")]


def layout(n, w, d):
    margin = max(int(3 * d), 30)
    H, W = n + 2 * margin, 2 * n + w + 2 * margin
    A = np.zeros((H, W), bool)
    B = np.zeros((H, W), bool)
    A[margin:margin + n, margin:margin + n] = True
    B[margin:margin + n, margin + n + w:margin + 2 * n + w] = True
    r = margin + n // 2
    pos = {"facing": (r, margin + n - 1), "centre": (r, margin + n // 2), "far": (r, margin)}
    return A, B, pos


def main():
    jobs = [(m, n, w, d, lev) for d in DS for n in SIZES for w in GAPS
            for m, levs in (("steering", MATRIX_R), ("ecoflux", MATRIX_P)) for lev in levs]
    path = out_path("two_patches.tsv")
    with open(path, "w") as f:
        f.write("model\td\tmatrix\tn\tgap\tposition\tdistinct\tdistinct_ext\tp_arrival_ext_lo\tseconds\n")
        for i, (model, n, w, d, lev) in enumerate(jobs):
            progress(i, len(jobs), f"{model} d={d:g} n={n} gap={w}")
            t0 = time.time()
            A, B, pos = layout(n, w, d)
            hab = A | B
            if model == "steering":
                net = dv.steering_network(np.where(hab, 1.0, lev), 4.0 / d**2)
            else:
                net = dv.ecoflux_network(np.where(hab, 1.0, lev), 1.5 / d**2)
            h = net.vec(hab)
            tg = np.array([net.index[rc] for rc in pos.values()])
            ex, lu = dv.exact(net, h, tg)
            S = ex.distinct(h)
            Sx = dv.excluded(lu, h, net.vec(A) > 0, tg, ex.Gvv)
            for j, name in enumerate(pos):
                f.write(f"{model}\t{d:g}\t{lev:g}\t{n}\t{w}\t{name}\t{S[j]:.6g}\t{Sx[j]:.6g}\t"
                        f"{1 - np.exp(-Sx[j]):.6g}\t{time.time() - t0:.2f}\n")
            f.flush()
    progress(len(jobs), len(jobs), "done")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
