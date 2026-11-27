"""Fit the degree-corrected stochastic block model in graph-tool's own interpreter.

Usage::

    <graph-tool's python> -I coverchecks/methods/dcsbm_fit.py <request.json> <result.json>
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# exit status when this interpreter's graph-tool is not the pinned version
WRONG_VERSION = 3


class VersionMismatchError(RuntimeError):
    """Raised when the interpreter's graph-tool is not the pinned version."""


def fit(request: dict[str, Any]) -> dict[str, Any]:
    """Fit the request's model, degree-corrected and on one thread, and return the result record.

    The request holds ``n`` vertices, ``directed``, ``edges`` as pairs of vertex indices, ``model``, ``seed``, and
    the pinned ``graph_tool`` version. The result holds the ``graph_tool`` version that ran, ``blocks`` (each
    vertex's group at the lowest level), ``description_length`` in nats, and ``seconds``, the fit's time without
    the import.

    Raises:
        VersionMismatchError: if this interpreter's graph-tool is not ``request['graph_tool']``.
        ValueError: if the model is neither ``flat`` nor ``nested``.

    """
    import graph_tool.all as gt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    version = gt.__version__.split()[0]
    if version != request['graph_tool']:
        msg = f'graph-tool {version} here; the DC-SBM control is pinned to graph-tool {request["graph_tool"]}'
        raise VersionMismatchError(msg)
    model, seed = request['model'], int(request['seed'])
    if model not in ('flat', 'nested'):
        msg = f'unknown DC-SBM model {model!r}; choose flat or nested'
        raise ValueError(msg)

    gt.openmp_set_num_threads(1)
    gt.seed_rng(seed)
    # numpy's global generator too
    # in case graph-tool's Python code draws from it
    np.random.seed(seed)

    graph = gt.Graph(directed=bool(request['directed']))
    graph.add_vertex(int(request['n']))
    if request['edges']:
        graph.add_edge_list(np.asarray(request['edges'], dtype=np.int64))

    start = time.perf_counter()
    if model == 'flat':
        state = gt.minimize_blockmodel_dl(graph, state=gt.BlockState, state_args={'deg_corr': True})
        lowest = state
    else:
        state = gt.minimize_nested_blockmodel_dl(graph, base_state=gt.BlockState, base_state_args={'deg_corr': True})
        lowest = state.get_levels()[0]
    seconds = time.perf_counter() - start
    return {
        'graph_tool': version,
        'blocks': [int(block) for block in lowest.get_blocks().a],
        'description_length': float(state.entropy()),
        'seconds': seconds,
    }


def main(argv: list[str]) -> int:
    """Read the request at ``argv[1]``, fit, and write the result to ``argv[2]``."""
    request = json.loads(Path(argv[1]).read_text())
    try:
        result = fit(request)
    except VersionMismatchError as error:
        print(error, file=sys.stderr)
        return WRONG_VERSION
    Path(argv[2]).write_text(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
