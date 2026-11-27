#!/usr/bin/env bash
# Fetch and build OSLOM 2.5 into `oslom2/` in the tools folder, where `coverchecks/methods/oslom.py` looks for it.
#
#   bash scripts/build_oslom.sh
#
# Needed on any new machine: the tools folder ($COVERCHECKS_TOOLS, else ~/.local/share/coverchecks) is per user
# and machine, the distribution is the authors' and not in this repository, and the binary is
# platform-specific -- a macOS arm64 build will not run on a Linux cluster node.
#
# ---------------------------------------------------------------------------
# Tarball source, in priority order:
#   1. $OSLOM_TARBALL, if set
#   2. vendor/oslom/OSLOM2.tar.gz, a local copy (not in the repository: the archive carries no
#      licence, so it is not redistributed)
#   3. $OSLOM_URL (default oslom.org), downloaded
#
# The site is no longer maintained, and the tarball behind that URL has been replaced at least
# once without a version change. vendor/oslom/README.md records the checksum below and an 
# archived copy of the file.
#
# Expected SHA256 of the build every result in runs/ came from:
#   3d1ff087449dbb715d1f74f37a5e064d0b61bfba29d64411e4f454d407d96d5e
# ---------------------------------------------------------------------------

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="${COVERCHECKS_TOOLS:-${XDG_DATA_HOME:-$HOME/.local/share}/coverchecks}"   # coverchecks/tools.py's tools_dir()
DEST="$TOOLS/oslom2"
URL="${OSLOM_URL:-https://oslom.org/code/OSLOM2.tar.gz}"
VENDORED="$REPO_ROOT/vendor/oslom/OSLOM2.tar.gz"
EXPECTED_SHA256="3d1ff087449dbb715d1f74f37a5e064d0b61bfba29d64411e4f454d407d96d5e"

# Prefer an explicit override, then the local copy, then the network.
TARBALL="${OSLOM_TARBALL:-}"
if [[ -z "$TARBALL" && -f "$VENDORED" ]]; then
  TARBALL="$VENDORED"
fi

mkdir -p "$DEST"

# each binary is built only if it is missing
# a binary counts as present if it runs: with no arguments it prints its usage and exits non-zero
runs_here() {
  local out
  out="$("$1" 2>&1 || true)"
  [[ -n "$out" ]] && ! grep -qiE 'exec format|cannot execute' <<<"$out"
}
MISSING=()
for bin in oslom_dir oslom_undir; do
  if [[ -x "$DEST/$bin" ]] && runs_here "$DEST/$bin"; then
    echo "$bin already present at $DEST/$bin"
    file "$DEST/$bin" 2>/dev/null || true
  else
    MISSING+=("$bin")
  fi
done
if [[ ${#MISSING[@]} -eq 0 ]]; then
  echo "Delete a binary and re-run to rebuild it."
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [[ -n "$TARBALL" ]]; then
  # preferred everywhere, and required on a cluster
  echo "Using local tarball: $TARBALL"
  cp "$TARBALL" "$WORK/oslom.tar.gz"
else
  echo "No local tarball at $VENDORED."
  echo "Downloading $URL"
  echo "  (set OSLOM_TARBALL=/path/to/OSLOM2.tar.gz to build a copy you already have)"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$WORK/oslom.tar.gz" "$URL"
  else
    wget -q -O "$WORK/oslom.tar.gz" "$URL"
  fi
fi

ACTUAL_SHA256="$(shasum -a 256 "$WORK/oslom.tar.gz" 2>/dev/null | cut -d' ' -f1 || \
                 sha256sum "$WORK/oslom.tar.gz" | cut -d' ' -f1)"
echo "sha256: $ACTUAL_SHA256"
if [[ "$ACTUAL_SHA256" == "$EXPECTED_SHA256" ]]; then
  echo "  ^ matches the build every result in runs/ came from."
else
  echo
  echo "  MISMATCH. Expected $EXPECTED_SHA256"
  echo "  This is NOT the build that produced the results in runs/, so numbers from it are"
  echo "  not directly comparable. Record this checksum next to any results you generate,"
  echo "  and see vendor/oslom/README.md before treating them as a continuation."
  echo
fi

tar -xzf "$WORK/oslom.tar.gz" -C "$WORK"

SRC_ROOT="$(dirname "$(find "$WORK" -name 'main_directed.cpp' -path '*OSLOM_files*' | head -1)")"
if [[ -z "$SRC_ROOT" ]]; then
  echo "FATAL: main_directed.cpp not found in the tarball -- layout changed upstream?" >&2
  find "$WORK" -maxdepth 3 -type d | sed 's/^/  /' >&2
  exit 1
fi
DIST_ROOT="$(cd "$SRC_ROOT/../.." && pwd)"

echo "Copying distribution to $DEST"
cp -R "$DIST_ROOT"/. "$DEST"/

# the directed and undirected binaries only
CXX="${CXX:-g++}"
for bin in "${MISSING[@]}"; do
  source="main_directed.cpp"
  [[ "$bin" == oslom_undir ]] && source="main_undirected.cpp"
  echo "Compiling $bin (this takes a minute)"
  "$CXX" -o "$DEST/$bin" "$DEST/Sources_2_5/OSLOM_files/$source" -O3 -w
  echo "Built: $DEST/$bin"
  file "$DEST/$bin" 2>/dev/null || true
done
echo
echo "Verify with:"
echo "  python -m pytest tests/test_oslom.py -q"
