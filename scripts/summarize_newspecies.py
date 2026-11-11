"""Collect results_new_<species>[suffix].txt into one table: results_new_summary[suffix].txt.

Usage: ``uv run python summarize_newspecies.py [suffix]`` (default: the suffix the environment gives exp_bbs_newspecies). Columns: frozen picks from P0, then for
each test period and response, the gain of the network, habitat amount and network + ha arms
minus the forest-fraction arm (positive = connectivity beats plain habitat).
"""

import re
import sys
from pathlib import Path

from ecoqs.out import out_dir
from exp_bbs_newspecies import SPECIES, SUFFIX

here = out_dir()
suffix = sys.argv[1] if len(sys.argv) > 1 else SUFFIX
cols = [(p, s) for p in ("P1", "P2") for s in ("route", "start")]
out = [f"# BBS-only new species{(' (' + suffix + ')') if suffix else ''}: gain minus forest fraction, "
       "held-out NB log-lik, spatial blocks",
       "# net / ha / net+ha per column; picks frozen on 2000-2011", "",
       f"{'species':8s} {'pick (network)':18s} {'pick (ha)':12s}" + "".join(f"{p + ' ' + s:>24s}" for p, s in cols)]
for sp in SPECIES:
    f = here / f"results_new_{sp}{suffix}.txt"
    if not f.exists():
        continue
    text = f.read_text()
    m = re.search(r"frozen: network (\S+ \S+ \S+), habitat amount (\S+ \S+)", text)
    if not m:
        out.append(f"{sp:8s} (incomplete)")
        continue
    row = f"{sp:8s} {m.group(1):18s} {m.group(2):12s}"
    for p, s in cols:
        block = re.search(rf"{p} \(\d+, \d+\), {s} response:.*?\n((?:    .*\n?)+)", text)
        if not block:
            row += f"{'.':>24s}"
            continue
        g = {ln[4:22].strip(): float(ln[22:31]) for ln in block.group(1).splitlines()}
        f0 = g["forest"]
        row += f"{g['network'] - f0:+8.1f}{g['habitat amount'] - f0:+8.1f}{g['network + ha'] - f0:+8.1f}"
    out.append(row)
text = "\n".join(out) + "\n"
print(text)
(here / f"results_new_summary{suffix}.txt").write_text(text)

# Absolute held-out metrics (runs that have them): route response, per test period.
mrow = re.compile(r"^    (.{18})\s+[+-]?\d+\.\d.*D2 (-?[\d.]+)  rho (-?[\d.nan]+)  AUC ([\d.nan]+)")
hdr = re.compile(r"(P[12]) \(\d+, \d+\), route response: .*effort only: D2 (-?[\d.]+)  rho (-?[\d.nan]+)  AUC ([\d.nan]+)")
arms = ("effort only", "forest", "habitat amount", "network", "network + ha")
mout = ["", "# Absolute held-out metrics, route response (all 50 stops): D2 = deviance explained "
        "(count R^2), AUC = detection AUROC", "# columns: effort only / forest / habitat amount / network / network + ha", "",
        f"{'species':8s} {'period':6s}" + "".join(f"{'D2 ' + a:>20s}" for a in arms) + "".join(f"{'AUC ' + a:>20s}" for a in arms)]
for sp in SPECIES:
    f = here / f"results_new_{sp}{suffix}.txt"
    if not f.exists() or "AUC" not in f.read_text():
        continue
    period, vals = None, {}
    for ln in f.read_text().splitlines():
        h = hdr.search(ln)
        if h:
            period = h.group(1)
            vals[period] = {"effort only": (float(h.group(2)), float(h.group(4)))}
            continue
        if not ln.startswith("    ") or "response" in ln:
            if ln.strip() == "" or "response" in ln:
                period = None if "route response" not in ln else period
            continue
        m = mrow.match(ln)
        if m and period:
            vals[period][m.group(1).strip()] = (float(m.group(2)), float(m.group(4)))
    for p in ("P1", "P2"):
        if p in vals:
            v = vals[p]
            mout.append(f"{sp:8s} {p:6s}" + "".join(f"{v[a][0]:>20.3f}" if a in v else f"{'.':>20s}" for a in arms)
                        + "".join(f"{v[a][1]:>20.3f}" if a in v else f"{'.':>20s}" for a in arms))
text += "\n".join(mout) + "\n"
print("\n".join(mout))
(here / f"results_new_summary{suffix}.txt").write_text(text)
