"""CoDA (Yang, McAuley, and Leskovec 2014)."""

from __future__ import annotations

import os
import platform
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.tools import tools_dir

# location of the driver per `scripts/build_coda.sh`
# overridable by `CODA_BINARY`
DEFAULT_BINARY = Path(os.environ.get('CODA_BINARY') or tools_dir() / 'coda' / 'coda_coverchecks')
# stock driver, overridable by `CODA_STOCK_BINARY`
STOCK_BINARY = Path(os.environ.get('CODA_STOCK_BINARY') or tools_dir() / 'coda' / 'coda_stock')
# the stock driver's `-c:` default
DEFAULT_K = 100
# the K values the stock driver will try for held-out selection
STOCK_SELECTION_KS = (5, 6, 8, 10, 13, 17, 22, 29, 39, 52, 100)
# `TCoda::GetCmtyVV`'s minimum community size
MIN_COMMUNITY_SIZE = 3
# one thread for every run
# the thread count changes the fitting algorithm
THREADS = 1


class CodaNotBuiltError(RuntimeError):
    """Raised when the CoDA binary is missing."""

    def __init__(self, path: Path) -> None:
        """Name the missing binary and the build script."""
        super().__init__(f'CoDA binary not found at {path}. Build it with:\n  bash scripts/build_coda.sh')


class CodaWrongPlatformError(RuntimeError):
    """Raised when the CoDA binary exists but was built for another platform."""

    def __init__(self, path: Path) -> None:
        """Name the binary, the platform, and the fix."""
        super().__init__(
            f'The CoDA binary at {path} was built for a different platform '
            f'(current: {platform.system()}/{platform.machine()}).\n'
            f'  Rebuild it here:  bash scripts/build_coda.sh\n'
            f'  or point COVERCHECKS_TOOLS (or CODA_BINARY) at a build for this platform.',
        )


class CodaCover(dict):
    """A cover, ``{community id: [node, ...]}``, that also records the K the fit used, as ``notes['coda_k']``.

    The harness writes the note onto the result row (`coverchecks.cluster.methods.run_parameter_set`).
    """

    def __init__(self, communities: dict[int, list[Any]], k: int) -> None:
        """Hold the communities and the K."""
        super().__init__(communities)
        self.notes = {'coda_k': k}


def relative_k(n_nodes: int, divisor: float) -> int:
    """Return the K of a relative setting: the node count over `divisor`, rounded, and at least one."""
    return max(1, round(n_nodes / divisor))


def write_edgelist(graph: nx.Graph | nx.DiGraph, path: Path) -> list[Any]:
    """Write the graph's arcs as 'source<TAB>target' with nodes as indices, and return the node of each index.

    Self-loops are dropped, and an undirected edge is written as both of its arcs.
    """
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    with path.open('w') as handle:
        for u, v in graph.edges():
            if u == v:
                continue
            handle.write(f'{index[u]}\t{index[v]}\n')
            if not graph.is_directed():
                handle.write(f'{index[v]}\t{index[u]}\n')
    return nodes


def read_output(path: Path) -> tuple[int, list[tuple[set[str], set[str]]]]:
    """Return the K the driver fitted and, per community, its out-members and in-members (as written)."""
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith('#K\t'):
        msg = f'{path} does not start with the driver\'s "#K" line'
        raise ValueError(msg)
    k = int(lines[0].split('\t')[1])
    body = lines[1:]
    if len(body) % 2:
        msg = f'{path} has an unpaired community line'
        raise ValueError(msg)
    communities = []
    for out_line, in_line in zip(body[::2], body[1::2], strict=True):
        out_fields, in_fields = out_line.split('\t'), in_line.split('\t')
        if out_fields[0] != 'out' or in_fields[0] != 'in':
            msg = f'{path}: expected an "out" line and an "in" line, got {out_fields[0]!r} and {in_fields[0]!r}'
            raise ValueError(msg)
        communities.append((set(out_fields[1:]), set(in_fields[1:])))
    return k, communities


def intersection_cover(communities: list[tuple[set[str], set[str]]], nodes: Sequence[Any]) -> dict[int, list[Any]]:
    """Return the intersection cover of the communities.

    Communities under :data:`MIN_COMMUNITY_SIZE` members are dropped.
    """
    kept = [out & into for out, into in communities]
    return dict(
        enumerate(
            sorted(nodes[int(name)] for name in members) for members in kept if len(members) >= MIN_COMMUNITY_SIZE
        )
    )


def _check_binary(binary: Path) -> None:
    if not binary.exists():
        raise CodaNotBuiltError(binary)


def coda(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    k: int | None = DEFAULT_K,
    *,
    seed: int,
    select: Sequence[int] | None = None,
    timeout: float | None = None,
    binary: Path | None = None,
) -> CodaCover:
    """Run CoDA on one thread at a fixed K, or with the authors' held-out selection of K.

    Arguments:
        graph: The graph, read unweighted.
        k: The number of communities, or None to select it from `select`.
        seed: The driver's `-s:`, which seeds `TCoda`'s random stream.
        select: The K that held-out selection tries, with `k` None, run as the stock driver runs it (`-cv:stock`).
        timeout: Seconds before the subprocess is killed (`subprocess.TimeoutExpired`).
        binary: The driver, if not :data:`DEFAULT_BINARY`.

    Returns:
        The cover, with the K fitted in ``notes['coda_k']``. A graph with no arc returns no community.

    """
    if (k is None) == (select is None):
        msg = 'give a fixed k, or k=None and the K for held-out selection'
        raise ValueError(msg)
    if k is not None and k < 1:
        msg = f'k must be positive, got {k}'
        raise ValueError(msg)
    binary = binary or DEFAULT_BINARY
    _check_binary(binary)
    if not any(u != v for u, v in graph.edges()):
        return CodaCover({}, k or 0)
    with tempfile.TemporaryDirectory(prefix='coda_') as work:
        edges, out = Path(work) / 'edges.tsv', Path(work) / 'cover.txt'
        nodes = write_edgelist(graph, edges)
        args = [f'-i:{edges}', f'-o:{out}', f'-s:{seed}', f'-nt:{THREADS}']
        args += [f'-c:{k}'] if k is not None else ['-c:-1', '-ks:' + ','.join(map(str, select)), '-cv:stock']  # ty: ignore[invalid-argument-type]
        try:
            done = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=timeout, check=False)
        except OSError as error:
            if error.errno == 8:  # noqa: PLR2004
                raise CodaWrongPlatformError(binary) from error
            raise
        if done.returncode != 0 or not out.exists():
            tail = '\n'.join((done.stdout + done.stderr).splitlines()[-10:])
            msg = f'CoDA failed (exit {done.returncode}) on {len(nodes)} nodes:\n{tail}'
            raise RuntimeError(msg)
        fitted, communities = read_output(out)
    if k is not None and fitted != k:
        msg = f'CoDA fitted K = {fitted}, not the {k} asked for'
        raise RuntimeError(msg)
    return CodaCover(intersection_cover(communities, nodes), fitted)
