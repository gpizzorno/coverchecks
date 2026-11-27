#!/usr/bin/env bash
# Build CoDA, SNAP's library through this project's driver, into `coda/` in the tools folder, where
# `coverchecks/methods/coda.py` looks for it.
#
#   bash scripts/build_coda.sh                 # gcc from Homebrew on macOS, g++ elsewhere
#   CXX=g++ bash scripts/build_coda.sh         # any GCC with OpenMP, e.g. the cluster's system g++
#
# Needed on any new machine: the tools folder is per user and machine, and the binary is platform-specific. The sources are
# the vendored SNAP tarball (vendor/coda/README.md), its SHA-256 checked before anything is built, and the driver
# vendor/coda/coda_coverchecks.cpp. The flags are SNAP's own (Makefile.config: -std=c++98 -O3 -DNDEBUG -fopenmp), applied by
# hand: on macOS SNAP's Makefile detects that `g++` is clang and turns OpenMP off. The campaigns run one thread
# (coverchecks/methods/coda.py), but the build keeps the library as its authors compile it.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${COVERCHECKS_TOOLS:-${XDG_DATA_HOME:-$HOME/.local/share}/coverchecks}"   # coverchecks/tools.py's tools_dir()
DEST="$TOOLS/coda"
SHA=6924a035aabd1ce0a547b94e995e142f29eb5040
TARBALL="$REPO_ROOT/vendor/coda/snap-$SHA.tar.gz"
EXPECTED=b5c4af8ad405e734035045eff7acea690c55a84d407aef85e1f37c043b8d7d1e
CXX="${CXX:-$( [[ "$(uname)" == Darwin ]] && echo /opt/homebrew/opt/gcc@15/bin/g++-15 || echo g++ )}"

actual="$( (shasum -a 256 "$TARBALL" 2>/dev/null || sha256sum "$TARBALL") | cut -d' ' -f1)"
[[ "$actual" == "$EXPECTED" ]] || { echo "SHA-256 mismatch for $TARBALL: $actual" >&2; exit 1; }

mkdir -p "$DEST/src"
SRC="$DEST/src/snap-$SHA"
[[ -d "$SRC" ]] || tar -xzf "$TARBALL" -C "$DEST/src"

FLAGS=(-std=c++98 -O3 -DNDEBUG -fopenmp -w)
cd "$DEST"
[[ -f Snap.o ]] || "$CXX" -c "${FLAGS[@]}" "$SRC/snap-core/Snap.cpp" -I"$SRC/glib-core" -o Snap.o
LIBRARY=("$SRC/snap-adv/agm.cpp" "$SRC/snap-adv/agmfit.cpp" "$SRC/snap-adv/agmfast.cpp" "$SRC/snap-adv/agmdirected.cpp")
INCLUDES=(-I"$SRC/snap-core" -I"$SRC/snap-adv" -I"$SRC/glib-core" -I"$SRC/snap-exp")
# each binary is linked under a new name and renamed into place, so that a run still using the old one keeps its file
"$CXX" "${FLAGS[@]}" -o coda_coverchecks.new "$REPO_ROOT/vendor/coda/coda_coverchecks.cpp" "${LIBRARY[@]}" Snap.o "${INCLUDES[@]}"
mv -f coda_coverchecks.new coda_coverchecks
# the stock driver, from the same objects, for tests/test_coda.py
"$CXX" "${FLAGS[@]}" -o coda_stock.new "$SRC/examples/coda/coda.cpp" -I"$SRC/examples/coda" "${LIBRARY[@]}" Snap.o \
  "${INCLUDES[@]}"
mv -f coda_stock.new coda_stock
echo "built $DEST/coda_coverchecks and $DEST/coda_stock with $CXX"
echo "Verify with:"
echo "  python -m pytest tests/test_coda.py -q"
