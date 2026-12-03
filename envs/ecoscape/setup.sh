#!/usr/bin/env bash
# Python environment for EcoScape, from the package versions bundled in the EcoScape reproduction
# archive (ecoscape_connectivity 0.2.3, scgt 0.0.32, ecoscape_utilities 0.0.45). Kept apart from the
# main ecoqs environment so its pins do not move uv.lock.
#
# Needs Homebrew GDAL (`brew install gdal`): scgt imports osgeo, whose bindings are built here
# against the installed GDAL. Writes envs/ecoscape/.venv and envs/ecoscape/requirements.lock.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pkgs="$(efx data path ecoscape-reproduction)/packages"
gdal_version="$(gdal-config --version)"

uv venv --clear --python cpython-3.12-macos-aarch64-none "$here/.venv"  # uv may otherwise pick an installed x86_64 build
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
