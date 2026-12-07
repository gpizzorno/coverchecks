"""Order Statistics Local Optimization Method--OSLOM--Lancichinetti et al. 2011."""

from __future__ import annotations

import errno
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.tools import tools_dir

# directed build, overridable per call or by `OSLOM_BINARY`
DEFAULT_BINARY = Path(os.environ.get('OSLOM_BINARY') or tools_dir() / 'oslom2' / 'oslom_dir')
# undirected build, overridable by `OSLOM_UNDIR_BINARY`
UNDIRECTED_BINARY = Path(os.environ.get('OSLOM_UNDIR_BINARY') or tools_dir() / 'oslom2' / 'oslom_undir')


class OslomNotBuiltError(RuntimeError):
    """Raised when the OSLOM binary is missing."""

    def __init__(self, path: Path) -> None:
        """Build the error with the commands that produce the binary."""
        super().__init__(
            f'OSLOM binary not found at {path}. Build it with:\n'
            f'  bash scripts/build_oslom.sh\n'
            f'or by hand: cd {path.parent} && g++ -o {path.name} '
            f'Sources_2_5/OSLOM_files/{"main_undirected" if "undir" in path.name else "main_directed"}.cpp -O3 -w',
        )


class OslomWrongPlatformError(RuntimeError):
    """Raised in place of an exec format error, when the OSLOM binary was built for a different architecture."""

    def __init__(self, path: Path) -> None:
        """Name the offending binary and the two things that fix it."""
        super().__init__(
            f'The OSLOM binary at {path} was built for a different platform '
            f'(current: {platform.system()}/{platform.machine()}).\n'
            f'  Rebuild it here:  bash scripts/build_oslom.sh\n'
            f'  or point COVERCHECKS_TOOLS (or OSLOM_BINARY) at a build for this platform.',
        )


def is_undirected(graph: nx.Graph | nx.DiGraph, weight: str | None = None) -> bool:
    """Return whether a graph is undirected for OSLOM's purposes.

    An `nx.Graph` is, and so is an `nx.DiGraph` with at least one arc and every
    arc matched by its reverse, carrying the same weight when `weight` is given.
    """
    if not graph.is_directed():
        return True
    if graph.number_of_edges() == 0:
        return False
    for source, target, data in graph.edges(data=True):
        if source == target:
            continue
        if not graph.has_edge(target, source):
            return False
        if weight is not None and data.get(weight, 1.0) != graph[target][source].get(weight, 1.0):
            return False
    return True


def binary_for(graph: nx.Graph | nx.DiGraph, weight: str | None = None, binary: Path | None = None) -> Path:
    """Return the OSLOM binary to use for a given graph."""
    if binary is not None:
        return Path(binary)
    return UNDIRECTED_BINARY if is_undirected(graph, weight) else DEFAULT_BINARY


def _write_edgelist(
    graph: nx.Graph | nx.DiGraph, path: Path, weight: str | None, index: dict[Any, int], *, undirected: bool = False
) -> None:
    """Write the edge list as ``source target [weight]``, with integer node ids."""
    seen: set[tuple[int, int]] = set()
    with path.open('w') as handle:
        for source, target, data in graph.edges(data=True):
            if source == target:
                continue  # OSLOM does not model self-loops
            if undirected:
                pair = (min(index[source], index[target]), max(index[source], index[target]))
                if pair in seen:
                    continue
                seen.add(pair)
            line = f'{index[source]}\t{index[target]}'
            if weight is not None:
                line += f'\t{float(data.get(weight, 1.0))}'
            handle.write(line + '\n')


def _parse_tp(path: Path, reverse: dict[int, Any]) -> dict[int, list[Any]]:
    """Read an OSLOM ``tp`` file."""
    communities: dict[int, list[Any]] = {}
    if not path.exists():
        return communities
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        members = [reverse[int(token)] for token in stripped.split() if token.isdigit()]
        if members:
            communities[len(communities)] = members
    return communities


def oslom(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    weight: str | None = None,
    threshold: float = 0.1,
    coverage: float = 0.5,
    runs: int = 10,
    higher_runs: int = 50,
    seed: int = 42,
    level: int = 0,
    min_community_size: int = 1,
    binary: Path | None = None,
    timeout: int = 3600,
) -> dict[int, list[Any]]:
    """Run OSLOM and return community ID -> members.

    Arguments:
        graph: NetworkX graph. An undirected one (:func:`is_undirected`) is run with `oslom_undir`, anything
            else with `oslom_dir`.
        weight: Edge attribute to pass as weight, for the weighted null model (`-w`), or None for the
            unweighted one (`-uw`).
        threshold: OSLOM's significance threshold `-t`, stricter when lower.
        coverage: OSLOM's `-cp`, in (0, 1), higher giving larger clusters.
        runs: `-r`, runs at the first hierarchical level.
        higher_runs: `-hr`, runs at higher levels. The papers read level 0 alone, so only `runs` acts on their
            reported results. With `-hr` lowered from 50 to ten and all else held fixed, OSLOM returned identical
            covers at every seed.
        seed: OSLOM's `-seed`.
        level: The hierarchical level to return, 0 the finest (`tp`) and 1 the next (`tp1`).
        min_community_size: Drop communities below this, which OSLOM does not do itself. A value of 1 keeps
            its output.
        binary: Path to a binary, by default the build matching the graph (:func:`binary_for`).
        timeout: Seconds before the subprocess is killed.

    Returns:
        Community ID -> list of node IDs, every node present, since a node claimed by no significant module comes
        back as a singleton (no `-singlet` is passed).

    """
    levels = _run(
        graph,
        weight=weight,
        threshold=threshold,
        coverage=coverage,
        runs=runs,
        higher_runs=higher_runs,
        seed=seed,
        binary=binary,
        timeout=timeout,
        levels=[level],
    )
    return dict(enumerate(m for m in levels[0].values() if len(m) >= min_community_size))


def oslom_levels(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    weight: str | None = None,
    threshold: float = 0.1,
    coverage: float = 0.5,
    runs: int = 10,
    higher_runs: int = 50,
    seed: int = 42,
    binary: Path | None = None,
    timeout: int = 3600,
) -> list[dict[int, list[Any]]]:
    """Run OSLOM once and return every hierarchical level it wrote, finest first.

    Arguments are those of :func:`oslom`.

    Returns:
        One cover per level, each community ID -> members, level 0 (`tp`) first.

    """
    return _run(
        graph,
        weight=weight,
        threshold=threshold,
        coverage=coverage,
        runs=runs,
        higher_runs=higher_runs,
        seed=seed,
        binary=binary,
        timeout=timeout,
        levels=None,
    )


def _run(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    *,
    weight: str | None,
    threshold: float,
    coverage: float,
    runs: int,
    higher_runs: int,
    seed: int,
    binary: Path | None,
    timeout: int,
    levels: list[int] | None,
) -> list[dict[int, list[Any]]]:
    """Run the binary once and parse the requested levels (None = every level written)."""
    binary = binary_for(graph, weight, binary)
    if not binary.exists():
        raise OslomNotBuiltError(binary)
    undirected = binary.resolve() == UNDIRECTED_BINARY.resolve() or 'undir' in binary.name
    if undirected and not is_undirected(graph, weight):
        msg = f'{binary.name} needs an undirected graph, and this one has unreciprocated arcs or weights'
        raise ValueError(msg)

    # a named oslom_dir on an undirected graph gets two arcs per edge
    work_graph = graph if undirected or graph.is_directed() else graph.to_directed()
    nodes = list(work_graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    reverse = dict(enumerate(nodes))

    work = Path(tempfile.mkdtemp(prefix='oslom-'))
    try:
        network = work / 'network.dat'
        _write_edgelist(work_graph, network, weight, index, undirected=undirected)

        # OSLOM must get a relative filename, run from the work directory
        # an absolute path makes it abort
        command = [
            str(binary.resolve()),
            '-f',
            network.name,
            '-w' if weight is not None else '-uw',
            '-t',
            str(threshold),
            '-cp',
            str(coverage),
            '-r',
            str(runs),
            '-hr',
            str(higher_runs),
            '-seed',
            str(seed),
        ]
        try:
            result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=timeout, check=False)
        except OSError as error:
            if error.errno == errno.ENOEXEC:
                raise OslomWrongPlatformError(binary) from error
            raise

        output_dir = work / 'network.dat_oslo_files'
        wanted = levels if levels is not None else range(1000)
        covers = []
        for level in wanted:
            path = output_dir / ('tp' if level == 0 else f'tp{level}')
            if levels is None and not path.exists():
                break
            covers.append(_parse_tp(path, reverse))
        # with `levels`=None, a run that writes no `tp` file leaves no cover at all
        if not covers or (not covers[0] and result.returncode != 0):
            msg = f'OSLOM failed (exit {result.returncode}): {result.stderr.strip()[:300]}'
            raise RuntimeError(msg)
        return covers
    finally:
        shutil.rmtree(work, ignore_errors=True)
