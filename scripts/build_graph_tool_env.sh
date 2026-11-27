#!/usr/bin/env bash
# Build the conda environment graph-tool runs in, for the DC-SBM control.
#
#   bash scripts/build_graph_tool_env.sh                  # into ~/.conda/envs/coverchecks-graph-tool
#   COVERCHECKS_GRAPH_TOOL_ENV=<prefix> bash scripts/build_graph_tool_env.sh
#
# graph-tool is not on PyPI. conda-forge builds it (LGPL-3.0-or-later). It gets an environment of its own because conda-forge's 
# graph-tool brings its own numpy and scipy, and `coverchecks`'s are pinned through pip (pyproject.toml). 
# coverchecks/methods/dcsbm.py runs each fit in this environment's interpreter, in a subprocess (coverchecks/methods/dcsbm_fit.py),
# and finds it at the default prefix below or at $COVERCHECKS_GRAPH_TOOL_PYTHON. With another prefix, export that variable
# before running the tests or submitting.
#
# The version is read from coverchecks/methods/dcsbm.py (GRAPH_TOOL_VERSION), and the wrapper refuses any other: between 2.98 and
# 3.9 the same seed gives different partitions.
#
# On linux-64 nothing is solved: the script installs the exact 46 packages listed in
# scripts/graph_tool_env.linux-64.txt (URL and md5 each, conda's @EXPLICIT format), and every client installs such a list
# without a solve. A solve cannot be trusted there, for two reasons:
#   - conda-forge builds 3.9 at x86-64 levels 1, 3 (AVX2) and 4 (AVX-512), and each build needs a package,
#     `_x86_64-microarch-level`, that only the CPU the client reports (`__archspec`) can satisfy. A client that reads the
#     CPU takes the AVX-512 build on an AVX-512 node, and a job on a node without AVX-512 would then die with an illegal
#     instruction.
#   - libmamba 1.5.3 to 1.5.9 name the CPU `x86_64-v4`, `-v3` or `-v2`, with a hyphen, where conda-forge's packages
#     expect `x86_64_v4` (fixed in 1.5.10), so no build of graph-tool 3.9 is installable through them. Their
#     CONDA_OVERRIDE_ARCHSPEC is ignored.
# The list holds the generic build, level 1 (`*_100`), which runs on every x86-64 node, the login node included, so one
# environment, built once, means every cluster result comes from one binary. Its provenance is in its header: solved
# for an `x86_64` CPU by micromamba 2.9.0. For nine CPUs from `x86_64` to `x86_64_v4` the solve differs only in
# `_x86_64-microarch-level`, a package without code that records the machine's level.
#
# graph-tool-base is graph-tool without its drawing dependencies (GTK, cairo), which inference does not use. Python
# 3.12, as in `coverchecks`. Re-running the script rebuilds the environment.
set -euo pipefail
cd "$(dirname "$0")/.."

PREFIX="${COVERCHECKS_GRAPH_TOOL_ENV:-$HOME/.conda/envs/coverchecks-graph-tool}"
VERSION=$(sed -n "s/^GRAPH_TOOL_VERSION = '\(.*\)'$/\1/p" coverchecks/methods/dcsbm.py)
[ -n "$VERSION" ] || { echo "GRAPH_TOOL_VERSION not found in coverchecks/methods/dcsbm.py" >&2; exit 1; }

if command -v mamba >/dev/null; then SOLVER=mamba
elif command -v micromamba >/dev/null; then SOLVER=micromamba
elif command -v conda >/dev/null; then SOLVER=conda
else
  echo "No mamba, micromamba or conda on PATH. On a cluster, load a Python module first (module avail python)." >&2
  exit 1
fi

if [ "$(uname -s)/$(uname -m)" = "Linux/x86_64" ]; then
  LOCK=scripts/graph_tool_env.linux-64.txt
  grep -Eq "/graph-tool-base-${VERSION//./\\.}-py312h[0-9a-f]+_100\.conda#[0-9a-f]{32}$" "$LOCK" \
    || { echo "$LOCK does not list graph-tool-base $VERSION's level-1 build" >&2; exit 1; }
  echo "Installing graph-tool $VERSION at $PREFIX with $SOLVER from $LOCK (no solve)"
  "$SOLVER" create -y -p "$PREFIX" --file "$LOCK"
else
  # elsewhere (osx-arm64, for one) conda-forge has a single build of 3.9 for Python 3.12, so a solve is safe
  echo "Building graph-tool $VERSION at $PREFIX with $SOLVER"
  "$SOLVER" create -y -p "$PREFIX" -c conda-forge --override-channels "python=3.12" "graph-tool-base==$VERSION"
fi

"$PREFIX/bin/python" -I -c "
import sys
import graph_tool
version = graph_tool.__version__.split()[0]
assert version == '$VERSION', f'graph-tool {version} installed, $VERSION pinned'
print(f'graph-tool {version} at {sys.executable}')
"
ls "$PREFIX/conda-meta" | grep -E '^(graph-tool-base|_x86_64-microarch-level|python|numpy|scipy)-[0-9]' || true

DEFAULT="$HOME/.conda/envs/coverchecks-graph-tool"
if [ "$PREFIX" != "$DEFAULT" ]; then
  echo "Not the default prefix: export COVERCHECKS_GRAPH_TOOL_PYTHON=$PREFIX/bin/python before running or submitting."
fi
