"""Summary table of the layers built for a species list (reads <out>/<key>/meta.json).

Usage: ``summarize_layers.py <out dir> <key,key,...>``
"""

import json
import sys
from pathlib import Path


def main() -> None:
    out, keys = Path(sys.argv[1]), sys.argv[2].split(",")
    print("key\tgroup\tcommon\trefine\tiucn_year\tgrid\thabitat_px\tdispersal_px")
    missing = []
    for k in keys:
        p = out / k / "meta.json"
        if not p.exists():
            missing.append(k)
            continue
        m = json.loads(p.read_text())
        g = m["grid"]["shape"]
        print(f"{k}\t{m['group']}\t{m['common']}\t{m['refine_method']}\t{m['iucn_year']}\t{g[0]}x{g[1]}\t"
              f"{m['habitat_px']}\t{m['dispersal_px']}")
    print(f"# {len(keys) - len(missing)}/{len(keys)} species built" + (f"; missing: {','.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
