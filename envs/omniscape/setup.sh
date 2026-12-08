#!/usr/bin/env bash
# Omniscape 0.6.2 (Julia project), pinned by Manifest.toml.
#
# Run with `efx env setup omniscape`. Installs the exact package versions in Manifest.toml into the
# Julia depot and precompiles them. Needs Julia 1.11, the version the Manifest was resolved with:
#   brew install juliaup && juliaup add 1.11 && juliaup default 1.11
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"

command -v julia >/dev/null || {
    echo "missing \`julia\`: brew install juliaup && juliaup add 1.11 && juliaup default 1.11" >&2; exit 1; }
v="$(julia --startup-file=no -e 'print(VERSION.major, ".", VERSION.minor)')"
want="$(sed -nE 's/^julia_version = "([0-9]+\.[0-9]+).*/\1/p' "$here/Manifest.toml")"
[[ "$v" == "$want" ]] || {
    echo "Julia $v found, Manifest.toml needs $want: juliaup add $want && juliaup default $want" >&2; exit 1; }

julia --startup-file=no --project="$here" -e '
    using Pkg
    Pkg.instantiate()
    Pkg.precompile()
    using Omniscape
    println("omniscape env ok; Omniscape ", pkgversion(Omniscape), ", Julia ", VERSION)'
