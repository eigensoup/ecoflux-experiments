"""Cache the raw IUCN Red List v4 assessments the 50-species layers were built from.

Usage: ``cache_redlist.py <layers dir> <out dir>``.

For each ``<layers dir>/<species>/meta.json`` this saves ``<out dir>/<species>.json``, the response of
``/assessment/<iucn_assessment_id>`` (habitats, elevation, scopes), so the habitat classes behind
``habitat_iucn.tif`` and ``resistance.csv`` stay reproducible if IUCN revises an assessment.
Existing files are kept. The token is read from the Keychain (service ``iucn-redlist-api``).
These are IUCN data: private, never redistributed.
"""

import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs" / "ecoscape"))
from redlist_v4 import API, keychain  # noqa: E402


def main() -> None:
    layers, out = (Path(a).expanduser() for a in sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {keychain('iucn-redlist-api')}"
    for meta_path in sorted(layers.glob("*/meta.json")):
        sp, meta = meta_path.parent.name, json.loads(meta_path.read_text())
        aid, dst = meta.get("iucn_assessment_id"), out / f"{meta_path.parent.name}.json"
        if aid is None or dst.exists():
            print(f"{sp}: {'kept' if dst.exists() else 'no assessment id'}", flush=True)
            continue
        r = s.get(f"{API}/assessment/{aid}", timeout=60)
        r.raise_for_status()
        dst.write_text(json.dumps({"fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "assessment_id": aid,
                                   "url": f"{API}/assessment/{aid}", "response": r.json()}, indent=1))
        print(f"{sp}: assessment {aid} saved", flush=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
