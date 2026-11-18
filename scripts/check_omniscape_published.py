"""Compare Omniscape maps computed here with the published ones from the EcoScape archive.

Usage, after ``exp_speed_baselines.py ... omniscape <case> <threads>`` for each case in the same run:

* ``check_omniscape_published.py <US-Conform dir> <species> <state> <radius> <threads>``
* ``check_omniscape_published.py <US-Conform dir> <species:state:radius,...> <threads>``

Prints, per case, the agreement of the two cumulative-current maps and the published and local
times, then a summary; exits nonzero if any case is missing or does not match.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import rasterio

from ecoqs.out import out_dir


def published_times(conform: Path) -> dict[tuple[str, str], float]:
    f = conform.parents[2] / "Notebooks" / "Omniscape" / "running_time.csv"
    return {(r["bird"], r["state"]): float(r["omniscape_time"]) for r in csv.DictReader(f.open())} if f.exists() else {}


def local_times() -> dict[tuple[str, str, str], float]:
    f = out_dir() / "results_speed_omniscape.tsv"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            p = line.split("\t")
            if p[0] == "omniscape":
                out[(p[1], p[2], p[3])] = float(p[5])
    return out


def compare(conform: Path, sp: str, st: str, radius: str, threads: str):
    ours_fn = out_dir() / f"omniscape_{sp}_{st}_d{radius}_{threads}" / "omniscape" / "cum_currmap.tif"
    pub_fn = conform / "Omniscape" / "output" / f"{sp}_{st}" / "cum_currmap.tif"
    if not ours_fn.exists():
        return None
    with rasterio.open(ours_fn) as a, rasterio.open(pub_fn) as b:
        x, y = a.read(1, masked=True).astype(float), b.read(1, masked=True).astype(float)
        same_grid = a.transform == b.transform and a.shape == b.shape
    both = ~(np.ma.getmaskarray(x) | np.ma.getmaskarray(y))
    u, v = np.asarray(x)[both], np.asarray(y)[both]
    rel_l1 = np.abs(u - v).sum() / np.abs(v).sum()
    corr = np.corrcoef(u, v)[0, 1]
    return same_grid, int(both.sum()), rel_l1, corr, same_grid and rel_l1 < 1e-3 and corr > 0.9999


def main() -> None:
    conform = Path(sys.argv[1])
    if len(sys.argv) == 6:
        cases, threads = [tuple(sys.argv[2:5])], sys.argv[5]
    else:
        cases, threads = [tuple(c.split(":")) for c in sys.argv[2].split(",")], sys.argv[3]
    pub, here = published_times(conform), local_times()
    print("species\tstate\tradius\tpixels\trel_L1\tcorrelation\tmatch\tpublished_s\there_s\tratio")
    bad, tp, th = 0, 0.0, 0.0
    for sp, st, r in cases:
        res = compare(conform, sp, st, r, threads)
        tpub, thr = pub.get((sp, st)), here.get((sp, st, r))
        if res is None:
            print(f"{sp}\t{st}\t{r}\t-\t-\t-\tMISSING\t{tpub}\t-\t-")
            bad += 1
            continue
        same, n, l1, c, ok = res
        bad += not ok
        if tpub and thr:
            tp, th = tp + tpub, th + thr
        ratio = f"{thr / tpub:.2f}" if tpub and thr else "-"
        print(f"{sp}\t{st}\t{r}\t{n}\t{l1:.2e}\t{c:.8f}\t{'MATCH' if ok else 'MISMATCH'}\t{tpub}\t{thr}\t{ratio}")
    print(f"# {len(cases) - bad}/{len(cases)} match; total time published {tp:.0f} s, here {th:.0f} s "
          f"({threads} threads), ratio {th / tp:.2f}" if tp else f"# {len(cases) - bad}/{len(cases)} match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
