#!/usr/bin/env bash
# EcoScape 0.2.3 (Python venv, PyTorch), as in the EcoScape paper's reproduction archive.
#
# Run with `efx env setup ecoscape`. Installs the package versions bundled in the reproduction
# archive (ecoscape_connectivity 0.2.3, scgt 0.0.32, ecoscape_utilities 0.0.45), so needs that
# archive unpacked (`efx data path ecoscape-reproduction`). Kept apart from the main ecoqs
# environment so its pins do not move uv.lock.
#
# Needs Homebrew GDAL (`brew install gdal`): scgt imports osgeo, whose bindings are built here
# against the installed GDAL. Writes envs/ecoscape/.venv and envs/ecoscape/requirements.lock.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
efx="${EFX:-efx}"

need() { command -v "$1" >/dev/null || { echo "missing \`$1\`: $2" >&2; exit 1; }; }
need uv "https://docs.astral.sh/uv/getting-started/installation/"
need gdal-config "brew install gdal (Debian/Ubuntu: apt install libgdal-dev)"
need "$efx" "uv tool install ecoflux-cli"
pkgs="$("$efx" data path ecoscape-reproduction)/packages"
[[ -f "$pkgs/ecoscape_connectivity-0.2.3.tar.gz" ]] || {
    echo "EcoScape packages not found in $pkgs: fetch and unpack the archive (efx data list -v)" >&2; exit 1; }
gdal_version="$(gdal-config --version)"

python=3.12
# On Apple silicon, uv may otherwise pick an installed x86_64 build.
[[ "$(uname -sm)" == "Darwin arm64" ]] && python=cpython-3.12-macos-aarch64-none
uv venv --clear --python "$python" "$here/.venv"
py="$here/.venv/bin/python"
uv pip install --python "$py" numpy setuptools wheel
# GDAL's Python bindings must match the C library, and need numpy at build time for array I/O.
uv pip install --python "$py" --no-build-isolation "gdal[numpy]==$gdal_version"
uv pip install --python "$py" torch rasterio scipy matplotlib pandas \
    "$pkgs/scgt-0.0.32.tar.gz" \
    "$pkgs/ecoscape_connectivity-0.2.3.tar.gz" \
    "$pkgs/ecoscape_utilities-0.0.45.tar.gz"
# Layer generation (habitat and permeability for new species). ecoscape_layers 0.0.7 imports
# ebird.api.get_taxonomy, removed in ebird-api 4; its IUCN calls are replaced by redlist_v4.py.
uv pip install --python "$py" "ebird-api>=3,<4" fiona "$pkgs/ecoscape_layers-0.0.7.tar.gz"
uv pip freeze --python "$py" > "$here/requirements.lock"
"$py" -c "import torch, ecoscape_connectivity, osgeo; print('ecoscape env ok; torch', torch.__version__, '; mps', torch.backends.mps.is_available())"
