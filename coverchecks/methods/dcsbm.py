"""The degree-corrected stochastic block model (Karrer and Newman 2011)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.methods.dcsbm_fit import WRONG_VERSION

# graph-tool version
# a different version is refused
GRAPH_TOOL_VERSION = '3.9'
# the two models, flat and hierarchical
MODELS = ('flat', 'nested')
# location where `scripts/build_graph_tool_env.sh` builds the environment
DEFAULT_ENV = Path.home() / '.conda' / 'envs' / 'coverchecks-graph-tool'
# environment variable pointing to another interpreter with graph-tool
PYTHON_VARIABLE = 'COVERCHECKS_GRAPH_TOOL_PYTHON'
_FIT_SCRIPT = Path(__file__).with_name('dcsbm_fit.py')
# variables withheld from graph-tool's interpreter
_NOT_INHERITED = frozenset({'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH', 'PYTHONPATH', 'PYTHONHOME'})


class GraphToolUnavailableError(RuntimeError):
    """Raised when no graph-tool interpreter is found, or when it runs another graph-tool than the pin."""

    def __init__(self, detail: str) -> None:
        """Build the error with the command that fixes it."""
        super().__init__(
            f'{detail}\nBuild the environment with `bash scripts/build_graph_tool_env.sh` (graph-tool '
            f'{GRAPH_TOOL_VERSION} from conda-forge, at {DEFAULT_ENV}), or set {PYTHON_VARIABLE} to an interpreter '
            f'that has that version.',
        )


class DcsbmCover(dict):
    """A partition that also records the fit's description length and time, as ``notes``.

    The harness writes each note onto the result row (`coverchecks.cluster.methods.run_parameter_set`).
    """

    def __init__(self, communities: dict[int, list[Any]], description_length: float, seconds: float) -> None:
        """Hold the groups, the description length (nats), and the fit's seconds."""
        super().__init__(communities)
        self.notes = {'dcsbm_dl': description_length, 'dcsbm_seconds': seconds}


def graph_tool_python() -> Path:
    """Return the interpreter that runs graph-tool: ``$COVERCHECKS_GRAPH_TOOL_PYTHON``, else :data:`DEFAULT_ENV`'s.

    Raises:
        GraphToolUnavailableError: if there is no interpreter there.

    """
    named = os.environ.get(PYTHON_VARIABLE)
    python = Path(named) if named else DEFAULT_ENV / 'bin' / 'python'
    if not python.is_file():
        source = f'${PYTHON_VARIABLE}' if named else 'the default environment'
        msg = f'no graph-tool interpreter at {python} ({source})'
        raise GraphToolUnavailableError(msg)
    return python


def dcsbm_partition(graph: nx.Graph | nx.DiGraph, *, model: str, seed: int) -> DcsbmCover:
    """Partition `graph` with the degree-corrected SBM, flat or nested, fitted by graph-tool at one seed.

    The fit runs on one thread, in graph-tool's interpreter (:func:`graph_tool_python`). At a fixed seed it also
    depends on the order of the graph's nodes and arcs.

    Arguments:
        graph: The graph, read with its directions if it is a DiGraph, and without weights.
        model: ``flat`` or ``nested`` (:data:`MODELS`).
        seed: graph-tool's random seed, a non-negative integer.

    Returns:
        Group -> members, every node of `graph` in exactly one group, with the fit's description length and time in
        ``notes``.

    Raises:
        ValueError: if `model` is not one of :data:`MODELS`, or `seed` is negative.
        GraphToolUnavailableError: if no interpreter with the pinned graph-tool is found.
        RuntimeError: if the fit fails, or does not place every node.

    """
    if model not in MODELS:
        msg = f'unknown DC-SBM model {model!r}; choose from {MODELS}'
        raise ValueError(msg)
    if seed < 0:
        msg = f'graph-tool needs a non-negative seed; got {seed}'
        raise ValueError(msg)
    nodes = list(graph.nodes())
    if not nodes:
        return DcsbmCover({}, 0.0, 0.0)
    index = {node: i for i, node in enumerate(nodes)}
    request = {
        'n': len(nodes),
        'directed': graph.is_directed(),
        'edges': [[index[source], index[target]] for source, target in graph.edges()],
        'model': model,
        'seed': int(seed),
        'graph_tool': GRAPH_TOOL_VERSION,
    }
    python = graph_tool_python()
    env = {key: value for key, value in os.environ.items() if key not in _NOT_INHERITED}
    env['OMP_NUM_THREADS'] = '1'
    with tempfile.TemporaryDirectory(prefix='dcsbm-') as work:
        request_path, result_path = Path(work) / 'request.json', Path(work) / 'result.json'
        request_path.write_text(json.dumps(request))
        completed = subprocess.run(
            [str(python), '-I', str(_FIT_SCRIPT), str(request_path), str(result_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if completed.returncode == WRONG_VERSION:
            raise GraphToolUnavailableError(completed.stderr.strip())
        if completed.returncode != 0 or not result_path.exists():
            tail = (completed.stderr or completed.stdout).strip()[-600:]
            msg = f'the DC-SBM fit failed (exit {completed.returncode}): {tail}'
            raise RuntimeError(msg)
        result = json.loads(result_path.read_text())
    blocks = result['blocks']
    if len(blocks) != len(nodes):
        msg = f'the DC-SBM fit placed {len(blocks)} of {len(nodes)} nodes'
        raise RuntimeError(msg)
    groups: dict[int, list[Any]] = {}
    for node, block in zip(nodes, blocks, strict=True):
        groups.setdefault(block, []).append(node)
    return DcsbmCover(
        dict(enumerate(groups[block] for block in sorted(groups))),
        float(result['description_length']),
        float(result['seconds']),
    )
