"""Sync the data root to the private Cloudflare R2 bucket, and verify it.

Usage: ``r2.py push [set ...]`` | ``r2.py verify [set ...]`` | ``r2.py list`` (default: every set).

Each set maps a local directory under the data root (``ECOFLUX_DATA``, default ``~/Data/ecoflux-data``)
to a key prefix in the bucket (``R2_BUCKET``, default ``ecoflux-data``):

* ``raw/``: inputs as obtained (eBird Status & Trends downloads, IUCN Red List responses, BBS and other
  public sources). Private: never served (eBird and IUCN terms forbid redistribution).
* ``derived/``: what our scripts build from them (species layers, full-resolution maps).
* ``runs/``: experiment runs (outputs, results, run records).
* ``web/``: the browser layers the app reads (``viz_web.py``); the only prefix the app's server route
  will sign URLs for.

``push`` runs ``aws s3 sync`` per set (size and mtime decide what to upload; symlinks are not followed,
so links to the public EcoScape archive are not copied). Multipart upload is disabled, so every object's
ETag is the MD5 of its bytes; ``verify`` compares those with local MD5s and writes
``catalog/manifest.json`` (key, size, md5, licence of every object) to the bucket.

Credentials: macOS Keychain services ``ecoflux-r2-key-id``, ``ecoflux-r2-secret`` and
``ecoflux-r2-account``, passed to ``aws`` in its environment only.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(os.environ.get("ECOFLUX_DATA", "~/Data/ecoflux-data")).expanduser()
BUCKET = os.environ.get("R2_BUCKET", "ecoflux-data")
ST = ["*/range.gpkg", "*/abundance_3km.tif"]  # eBird Status & Trends downloads kept beside the layers
NEVER = ["*.partial.tif", "*.partial.toml", ".DS_Store", "*/inputs/*"]  # inputs/ are rebuilt from layers

# name: (local dir, key prefix, include patterns (None = all), exclude patterns, licence)
SETS = {
    "ebird-st": ("derived/layers", "raw/ebird-st/2023", ST, [],
                 "eBird Status & Trends 2023 (Cornell Lab): non-commercial use, no redistribution"),
    "iucn-redlist": ("sources/iucn-redlist", "raw/iucn-redlist", None, [],
                     "IUCN Red List API v4 responses: non-commercial use, no redistribution"),
    "bbs": ("sources/bbs-2026", "raw/bbs-2026", None, [], "USGS North American Breeding Bird Survey: public domain"),
    "bbs-routes": ("sources/bbs-routes-1999", "raw/bbs-routes-1999", None, [], "USGS BBS routes: public domain"),
    "avonet": ("sources/avonet", "raw/avonet", None, [], "AVONET (Tobias et al. 2022): CC BY 4.0"),
    "tiger": ("sources/tiger-2023", "raw/tiger-2023", None, [], "US Census TIGER/Line 2023: public domain"),
    "layers": ("derived/layers", "derived/layers", None, ST,
               "derived from IUCN and eBird Status & Trends: private, no redistribution"),
    "viz": ("derived/viz", "derived/viz", None, [], "ecoflux / EcoScape / Omniscape maps on IUCN + eBird inputs: private"),
    "runs": ("runs", "runs", None, [], "ecoflux experiment runs: private"),
    "web": ("derived/viz-web", "web", ["*.json", "*.tif"], [], "browser layers: served to signed-in viewers only"),
}


def keychain(service: str) -> str:
    return subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                          capture_output=True, text=True, check=True).stdout.strip()


def aws_env() -> tuple[dict, str]:
    cfg = Path(tempfile.mkdtemp(prefix="r2-")) / "config"
    # One PUT per object (R2 accepts up to 5 GB), so ETag = MD5; R2 needs no request checksums.
    cfg.write_text("[default]\nregion = auto\nrequest_checksum_calculation = when_required\n"
                   "response_checksum_validation = when_required\n"
                   "s3 =\n  multipart_threshold = 5GB\n  max_concurrent_requests = 4\n")
    env = os.environ | {"AWS_ACCESS_KEY_ID": keychain("ecoflux-r2-key-id"),
                        "AWS_SECRET_ACCESS_KEY": keychain("ecoflux-r2-secret"),
                        "AWS_CONFIG_FILE": str(cfg), "AWS_SHARED_CREDENTIALS_FILE": os.devnull}
    return env, f"https://{keychain('ecoflux-r2-account')}.r2.cloudflarestorage.com"


def local_files(name: str):
    """(path, key) of every file in a set, with the same filters ``push`` gives ``aws s3 sync``."""
    src, prefix, inc, exc, _ = SETS[name]
    base = ROOT / src
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base).as_posix()
        if p.is_symlink() or not p.is_file() or any(fnmatch(rel, x) for x in NEVER + exc):
            continue
        if inc is None or any(fnmatch(rel, x) for x in inc):
            yield p, f"{prefix}/{rel}"


def push(names, env, endpoint) -> None:
    for name in names:
        src, prefix, inc, exc, _ = SETS[name]
        args = [a for x in NEVER + exc for a in ("--exclude", x)]
        if inc is not None:
            args += ["--exclude", "*"] + [a for x in inc for a in ("--include", x)]
        print(f"== {name}: {ROOT / src} -> s3://{BUCKET}/{prefix}", flush=True)
        subprocess.run(["aws", "s3", "sync", str(ROOT / src), f"s3://{BUCKET}/{prefix}", "--endpoint-url", endpoint,
                        "--no-follow-symlinks", "--only-show-errors", "--no-progress", *args], env=env, check=True)


def remote(prefix: str, env, endpoint) -> dict:
    out = subprocess.run(["aws", "s3api", "list-objects-v2", "--bucket", BUCKET, "--prefix", prefix + "/",
                          "--endpoint-url", endpoint, "--query", "Contents[].[Key,Size,ETag]", "--output", "json"],
                         env=env, capture_output=True, text=True, check=True).stdout
    return {k: (s, e.strip('"')) for k, s, e in (json.loads(out) or [])}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(names, env, endpoint) -> bool:
    ok, rows = True, []
    for name in names:
        objs = remote(SETS[name][1], env, endpoint)
        bad = 0
        for p, key in local_files(name):
            m = md5(p)
            if objs.get(key) != (p.stat().st_size, m):
                bad += 1
                print(f"  MISMATCH {key}: local {p.stat().st_size} {m}, bucket {objs.get(key)}", flush=True)
            rows.append({"key": key, "size": p.stat().st_size, "md5": m, "set": name, "licence": SETS[name][4]})
        n = sum(1 for _ in local_files(name))
        print(f"{name}: {n - bad}/{n} objects match", flush=True)
        ok &= bad == 0
    man = Path(tempfile.mkdtemp(prefix="r2-")) / "manifest.json"
    man.write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sets": names, "objects": rows}, indent=0))
    subprocess.run(["aws", "s3", "cp", str(man), f"s3://{BUCKET}/catalog/manifest.json", "--endpoint-url", endpoint,
                    "--only-show-errors"], env=env, check=True)
    return ok


def main() -> None:
    cmd, names = (sys.argv[1] if len(sys.argv) > 1 else "list"), sys.argv[2:] or list(SETS)
    if unknown := [n for n in names if n not in SETS]:
        sys.exit(f"unknown sets {unknown}; known: {', '.join(SETS)}")
    if cmd == "list":
        for n in names:
            files = list(local_files(n))
            print(f"{n:13s} {len(files):6d} files {sum(p.stat().st_size for p, _ in files) / 1e9:7.2f} GB  -> {SETS[n][1]}/")
        return
    env, endpoint = aws_env()
    if cmd == "push":
        push(names, env, endpoint)
    elif cmd == "verify":
        sys.exit(0 if verify(names, env, endpoint) else 1)
    else:
        sys.exit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main()
