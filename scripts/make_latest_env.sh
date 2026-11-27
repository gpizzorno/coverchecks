#!/bin/sh
# Build `.venv-latest`, the latest release of each graph library and graph-tool, beside the pinned `.venv`.
#
#     sh scripts/make_latest_env.sh
#     .venv-latest/bin/python scripts/check_public_q_ov.py --out runs/public_q_ov_latest.json
#
# graph-tool is not on PyPI, so this is a conda environment (conda-forge, through micromamba), not a venv.
# Everything a conda-forge package exists for comes from conda-forge, so pip never replaces the numpy that
# graph-tool was built against; only research-helpers and coverchecks itself (editable, without its pins) come from pip.
# Install micromamba first if it is missing:
#
#     curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xj -C ~/.local bin/micromamba
set -eu
MAMBA=${MAMBA:-micromamba}
command -v "$MAMBA" >/dev/null || MAMBA="$HOME/.local/bin/micromamba"
cd "$(dirname "$0")/.."
"$MAMBA" create -y -p ./.venv-latest -c conda-forge --override-channels \
  python graph-tool networkx python-igraph leidenalg cdlib pip \
  matplotlib pandas scipy scikit-learn seaborn pyyaml
./.venv-latest/bin/pip install research-helpers
./.venv-latest/bin/pip install --no-deps -e .
./.venv-latest/bin/python -c "import graph_tool, networkx, igraph, cdlib; print('graph-tool', graph_tool.__version__, \
'networkx', networkx.__version__, 'igraph', igraph.__version__)"
