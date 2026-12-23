#!/bin/sh
# Fails when the packages built into this repository differ from ci/allowed-crates.txt.
set -eu
cd "$(dirname "$0")/.."
tree=$(cargo tree --locked --workspace --all-features --target all -e normal,build,dev --prefix none)
printf '%s\n' "$tree" | awk 'NF { print $1 }' | LC_ALL=C sort -u | diff ci/allowed-crates.txt - || {
    echo "check-deps: dependencies changed; if intended, update ci/allowed-crates.txt in the same PR" >&2
    exit 1
}
