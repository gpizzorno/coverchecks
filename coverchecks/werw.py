"""Module implementing WERW-Kpath as a pre-processor for community detection."""

from __future__ import annotations

import math
import random
from typing import Any

import networkx as nx

# De Meo et al. (2013) recommended path length
DEFAULT_KAPPA = 20

# every edge's starting weight (Algorithm 2, line 1)
_BASE_WEIGHT = 1.0


class WerwError(ValueError):
    """Raised when a graph cannot support a kappa-path walk."""


def werw_kpath(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    kappa: int = DEFAULT_KAPPA,
    walks: int | None = None,
    *,
    traversal: str = 'both',
    source: str = 'degree',
    initial_weight: str | None = None,
    reinforce: bool = True,
    rescale: bool = True,
    seed: int = 42,
) -> dict[tuple[Any, Any], float]:
    """Compute kappa-path edge centrality for every edge.

    The centrality and its random-walk approximation are those of De Meo et al. (2013).

    Arguments:
        graph: NetworkX graph, directed or not. Self-loops are never traversed and keep the
            base weight.
        kappa: Maximum edges in one walk, at least 1, at a cost linear in kappa.
        walks: Number of walks (`rho`), or None for `|V| log |V|`, which bounds the error by
            `1/|V|` (Theorem 4.2).
        traversal: `'both'` to walk the underlying undirected adjacency, or `'out'` to follow
            out-edges only, the same on an undirected graph. Weight always accrues to the
            graph's own directed edge.
        source: How each walk's start vertex is drawn, `'degree'` in proportion to degree
            or `'uniform'` (Algorithm 2, line 4).
        initial_weight: Edge attribute seeding `omega` in place of 1.0, an extension beyond the
            paper. Non-positive values are refused.
        reinforce: True to select each step in proportion to the edge's current `omega` (Eq. 4,
            Algorithm 1), False to select uniformly amongst the untraversed incident edges
            (Definition 3). The two are materially different measures.
        rescale: Divide the result by its mean, so that the mean weight is 1.0. False returns
            `omega/rho` as Algorithm 2, line 6, defines it.
        seed: Seed of a local RNG, leaving the global random state untouched.

    Returns:
        Dict of `(source, target)` -> centrality, one entry per edge of `graph`. Keys are the
        graph's own edges, so an undirected graph yields one entry per undirected edge.

    Raises:
        WerwError: if the graph has no edges, if no vertex can start a walk, or if
            `initial_weight` names an attribute holding a non-positive value.

    """
    if kappa < 1:
        msg = f'kappa must be at least 1, got {kappa}'
        raise ValueError(msg)
    if traversal not in {'both', 'out'}:
        msg = f"traversal must be 'both' or 'out', got {traversal!r}"
        raise ValueError(msg)
    if source not in {'degree', 'uniform'}:
        msg = f"source must be 'degree' or 'uniform', got {source!r}"
        raise ValueError(msg)

    edges = [(u, v) for u, v in graph.edges() if u != v]
    if not edges:
        msg = 'graph has no edges other than self-loops, so there is nothing to weight'
        raise WerwError(msg)

    omega = _initial_omega(graph, edges, initial_weight)
    adjacency = _adjacency(graph, edges, traversal=traversal)

    nodes = [node for node in graph.nodes() if adjacency.get(node)]
    if not nodes:
        msg = f'no vertex has an outgoing step available under traversal={traversal!r}'
        raise WerwError(msg)

    rng = random.Random(seed)
    rho = walks if walks is not None else _default_walks(graph.number_of_nodes())
    starts = _draw_starts(rng, nodes, adjacency, rho, source=source)

    for start in starts:
        _propagate(rng, adjacency, omega, start, kappa, reinforce=reinforce)

    centrality = {edge: omega[edge] / rho for edge in omega}
    for loop in nx.selfloop_edges(graph):
        centrality.setdefault(tuple(loop), _BASE_WEIGHT / rho)

    if rescale:
        mean = sum(centrality.values()) / len(centrality)
        centrality = {edge: value / mean for edge, value in centrality.items()}
    return centrality


def weighted_by_werw(
    graph: nx.Graph | nx.DiGraph,
    attribute: str = 'werw',
    **kwargs: Any,
) -> nx.Graph | nx.DiGraph:
    """Return a copy of `graph` with kappa-path edge centrality stored on every edge.

    Arguments:
        graph: The graph to weight.
        attribute: Edge attribute to write, distinct from `'weight'` by default.
        **kwargs: Forwarded to :func:`werw_kpath`.

    Returns:
        A copy carrying the new attribute.

    """
    weighted = graph.copy()
    for edge, value in werw_kpath(graph, **kwargs).items():
        if weighted.has_edge(*edge):
            weighted[edge[0]][edge[1]][attribute] = value
    return weighted


def _default_walks(n_nodes: int) -> int:
    """Return `rho = |V| log |V|`, the walk count that bounds the error by `1/|V|` (Theorem 4.2)."""
    return max(1, int(n_nodes * math.log(max(n_nodes, 2))))


def _initial_omega(
    graph: nx.Graph | nx.DiGraph,
    edges: list[tuple[Any, Any]],
    initial_weight: str | None,
) -> dict[tuple[Any, Any], float]:
    """Start every edge at 1.0 (Algorithm 2, line 1), or at an existing attribute."""
    if initial_weight is None:
        return dict.fromkeys(edges, _BASE_WEIGHT)

    omega = {}
    for edge in edges:
        value = float(graph[edge[0]][edge[1]].get(initial_weight, _BASE_WEIGHT))
        if value <= 0:
            msg = (
                f'edge {edge} has {initial_weight}={value}, but omega drives the selection '
                f'probability of Eq. 4--a non-positive value makes the edge unreachable '
                f'for every walk. Shift or filter the weights first.'
            )
            raise WerwError(msg)
        omega[edge] = value
    return omega


def _adjacency(
    graph: nx.Graph | nx.DiGraph,
    edges: list[tuple[Any, Any]],
    *,
    traversal: str,
) -> dict[Any, list[tuple[Any, tuple[Any, Any]]]]:
    """Map each vertex to the (neighbour, edge key) steps available from it.

    The edge key is always the graph's own edge, so weight accrues to the directed arc even
    when `traversal='both'` walks along it backwards.
    """
    adjacency: dict[Any, list[tuple[Any, tuple[Any, Any]]]] = {node: [] for node in graph}
    for edge in edges:
        tail, head = edge
        adjacency[tail].append((head, edge))
        if traversal == 'both' or not graph.is_directed():
            adjacency[head].append((tail, edge))
    return adjacency


def _draw_starts(
    rng: random.Random,
    nodes: list[Any],
    adjacency: dict[Any, list[tuple[Any, tuple[Any, Any]]]],
    rho: int,
    *,
    source: str,
) -> list[Any]:
    """Draw `rho` start vertices."""
    if source == 'uniform':
        return rng.choices(nodes, k=rho)
    return rng.choices(nodes, weights=[len(adjacency[node]) for node in nodes], k=rho)


def _propagate(  # noqa: PLR0913
    rng: random.Random,
    adjacency: dict[Any, list[tuple[Any, tuple[Any, Any]]]],
    omega: dict[tuple[Any, Any], float],
    start: Any,
    kappa: int,
    *,
    reinforce: bool,
) -> None:
    """Walk one simple kappa-path (Algorithm 1), incrementing `omega` as it goes.

    The walk stops at `kappa` edges, or when this walk has already used every edge at the current
    vertex (Eq. 6).
    """
    traversed: set[tuple[Any, Any]] = set()
    current = start
    for _ in range(kappa):
        available = [step for step in adjacency[current] if step[1] not in traversed]
        if not available:
            return
        neighbour, edge = _choose(rng, available, omega) if reinforce else rng.choice(available)
        omega[edge] += 1.0
        traversed.add(edge)
        current = neighbour


def _choose(
    rng: random.Random,
    available: list[tuple[Any, tuple[Any, Any]]],
    omega: dict[tuple[Any, Any], float],
) -> tuple[Any, tuple[Any, Any]]:
    """Pick a step with probability proportional to the edge's current weight (Eq. 4)."""
    if len(available) == 1:
        return available[0]
    total = sum(omega[edge] for _, edge in available)
    target = rng.random() * total
    running = 0.0
    for step in available:
        running += omega[step[1]]
        if running >= target:
            return step
    return available[-1]
