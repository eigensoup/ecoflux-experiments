"""IUCN Red List API v4 for ecoscape_layers 0.0.7, whose RedList class calls the retired v3 API.

``RedListV4`` keeps the v3 interface (``get_scientific_name``, ``get_habitat_data``,
``get_elevation``) and its output format, so ``LayerGenerator`` works unchanged once its
``redlist`` attribute is replaced (``use_v4(generator, token)``). Differences from v3:

* the token goes in an ``Authorization: Bearer`` header (v3 took ``?token=``);
* habitats come from the latest global assessment (``/taxa/scientific_name`` then
  ``/assessment/<id>``); v4 writes codes as ``1_4`` and keys as ``majorImportance``, converted
  here to v3's ``1.4`` and ``majorimportance``;
* elevation limits come from the assessment's ``supplementary_info``;
* eBird codes are translated to scientific names with eBird's public taxonomy endpoint, so no
  eBird API 2.0 key is needed (v3's path used one through ``ebird.api.get_taxonomy``).

Tokens are read from the macOS Keychain by ``keychain(service)``; nothing is written to disk.
"""

import subprocess

import requests
from ecoscape_layers.redlist import RedList

API = "https://api.iucnredlist.org/api/v4"
TAXONOMY = "https://api.ebird.org/v2/ref/taxonomy/ebird"
# Names that differ between eBird and the Red List (as in ecoscape_layers 0.0.7).
NAME_FIXES = {"whhwoo": "Leuconotopicus albolarvatus", "yebmag": "Pica nutalli",
              "pilwoo": "Hylatomus pileatus", "recwoo": "Leuconotopicus borealis"}


def keychain(service: str) -> str:
    """A secret stored with ``security add-generic-password -s <service> -w``."""
    return subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                          capture_output=True, text=True, check=True).stdout.strip()


class RedListV4(RedList):
    def __init__(self, redlist_key: str, ebird_key: str | None = None):
        super().__init__(redlist_key, ebird_key)
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {redlist_key}"
        self._assessments: dict[str, dict] = {}

    def get(self, path: str, **params) -> dict:
        r = self.session.get(f"{API}/{path}", params=params, timeout=60)
        r.raise_for_status()
        return r.json()

    def get_scientific_name(self, species_code: str) -> str | None:
        if species_code in NAME_FIXES:
            return NAME_FIXES[species_code]
        r = requests.get(TAXONOMY, params={"fmt": "json", "species": species_code}, timeout=60)
        r.raise_for_status()
        rows = r.json()
        return rows[0]["sciName"] if rows else None

    def assessment(self, name: str) -> dict:
        """The latest global assessment of a species (cached)."""
        if name not in self._assessments:
            genus, species = name.split()[:2]
            taxa = self.get("taxa/scientific_name", genus_name=genus, species_name=species)
            glob = [a for a in taxa["assessments"]
                    if any(s.get("description", {}).get("en") == "Global" for s in a.get("scopes", []))]
            latest = [a for a in glob if a.get("latest")] or sorted(glob, key=lambda a: a["year_published"])[-1:]
            if not latest:
                raise LookupError(f"no global IUCN assessment for {name}")
            self._assessments[name] = self.get(f"assessment/{latest[0]['assessment_id']}")
        return self._assessments[name]

    def get_habitat_data(self, name: str, region=None) -> list[dict]:
        if region is not None:
            raise NotImplementedError("regional assessments are not supported with the v4 API here")
        habs = []
        for h in self.assessment(name).get("habitats", []):
            code = h["code"].replace("_", ".")
            if code.count(".") > 1:  # keep level 2 (xx.xx), as v3's code did
                code = ".".join(code.split(".")[:2])
            if "." not in code:  # a level-1 class: no level-2 map code
                continue
            major, minor = code.split(".")
            habs.append({
                "code": code,
                "habitat": h.get("description", {}).get("en", ""),
                "suitability": h.get("suitability"),
                "season": h.get("season"),
                "majorimportance": h.get("majorImportance"),
                "map_code": int(major + minor.zfill(2)),
                "resistance": 0 if h.get("majorImportance") == "Yes" else 0.1,
            })
        return habs

    def get_elevation(self, name: str) -> tuple[float, float]:
        info = self.assessment(name).get("supplementary_info") or {}
        lo, hi = info.get("lower_elevation_limit"), info.get("upper_elevation_limit")
        return (lo if lo is not None else -10000), (hi if hi is not None else 10000)


def use_v4(generator, redlist_key: str, ebird_key: str | None = None):
    """Point an ecoscape_layers LayerGenerator at the v4 API."""
    generator.redlist = RedListV4(redlist_key, ebird_key)
    return generator
