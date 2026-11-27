"""Module for managing connector hubs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import binom, hypergeom

NULL_MODELS = ('degree', 'er')

# a node touching this share of communities while placed
# in `MAX_PLACED` or fewer is a connector
DEFAULT_TOUCH_RATIO = 0.5
MAX_PLACED = 1
DEFAULT_ALPHA = 0.05


def _undirected(graph: nx.Graph | nx.DiGraph) -> nx.Graph:
    return graph.to_undirected() if graph.is_directed() else graph


def highest_degree(graph: nx.Graph | nx.DiGraph, count: int | None = None) -> list[Any]:
    """Return the nodes with the most distinct neighbours, in either direction, highest first.

    The package's one definition of "highest-degree node", counting a reciprocated pair once.
    Ties go to the lower label as text.

    Arguments:
        graph: directed or undirected.
        count: how many to return, or None for all.

    Returns:
        Nodes, highest first.

    """
    undirected = _undirected(graph)
    ranked = sorted(undirected.nodes(), key=lambda node: (-undirected.degree(node), str(node)))
    return ranked if count is None else ranked[:count]


def distinct_degree(graph: nx.Graph | nx.DiGraph, node: Any) -> int:
    """Return the number of distinct neighbours of `node` in either direction, as :func:`highest_degree` ranks."""
    if graph.is_directed():
        return len(set(graph.predecessors(node)) | set(graph.successors(node)))  # ty: ignore[missing-attribute]
    return graph.degree(node)


def _benjamini_hochberg(pvalues: np.ndarray, alpha: float) -> np.ndarray:
    """Return a boolean mask of the hypotheses that survive BH-FDR control at `alpha`."""
    if pvalues.size == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    thresholds = alpha * np.arange(1, pvalues.size + 1) / pvalues.size
    passing = np.where(ranked <= thresholds)[0]
    keep = np.zeros(pvalues.size, dtype=bool)
    if passing.size:
        # every hypothesis up to the largest passing rank is accepted
        keep[order[: passing.max() + 1]] = True
    return keep


def attachment_pvalues(
    graph: nx.Graph | nx.DiGraph,
    cover: Mapping[Any, Sequence[Any]],
    node: Any,
    *,
    null: str = 'degree',
) -> dict[Any, float]:
    """Return the p-value for `node` being attached more than expected, per community.

    Arguments:
        graph: The graph the cover was detected on.
        cover: Community id -> members.
        node: The node to test, excluded from each community before testing. Members not in
            `graph` are skipped.
        null: ``'degree'`` for the hypergeometric conditioned on the node's degree, as OSLOM uses,
            or ``'er'`` for the binomial against the graph's density, as Surprise uses. The choice
            changes the answer substantially and must be reported.

    Returns:
        Community id -> `P(X >= observed)`, omitting a community with no other member in `graph`.

    Raises:
        ValueError: If `null` is not a known model, or `node` is not in the graph.

    """
    if null not in NULL_MODELS:
        msg = f'null must be one of {NULL_MODELS}, got {null!r}'
        raise ValueError(msg)
    if node not in graph:
        msg = f'node {node!r} is not in the graph'
        raise ValueError(msg)

    undirected = _undirected(graph)
    degree = dict(undirected.degree())
    total_stubs = sum(degree.values())
    n_nodes = undirected.number_of_nodes()
    possible_pairs = n_nodes * (n_nodes - 1) / 2
    density = undirected.number_of_edges() / possible_pairs if possible_pairs else 0.0
    neighbours = set(undirected.neighbors(node))
    node_degree = degree[node]

    pvalues: dict[Any, float] = {}
    for community, members in cover.items():
        # members absent from the graph are skipped
        others = {member for member in set(members) - {node} if member in degree}
        if not others:
            continue
        observed = len(neighbours & others)
        if null == 'degree':
            module_stubs = sum(degree[member] for member in others)
            pvalues[community] = float(
                hypergeom.sf(observed - 1, total_stubs, module_stubs, node_degree),
            )
        else:
            pvalues[community] = float(binom.sf(observed - 1, len(others), density))
    return pvalues


def connector_hubs(
    graph: nx.Graph | nx.DiGraph,
    cover: Mapping[Any, Sequence[Any]],
    *,
    touch_ratio: float = DEFAULT_TOUCH_RATIO,
    max_placed: int = MAX_PLACED,
) -> list[Any]:
    """Find nodes that reach most of the cover but were placed in almost none of it.

    Arguments:
        graph: The graph the cover was detected on.
        cover: Community id -> members.
        touch_ratio: Minimum share of communities the node must be adjacent to.
        max_placed: Maximum memberships it may already hold to still count as a connector.

    Returns:
        Candidate nodes, most-touching first.

    """
    undirected = _undirected(graph)
    placed: dict[Any, int] = {}
    for members in cover.values():
        for member in members:
            placed[member] = placed.get(member, 0) + 1

    total = len(cover)
    found = []
    for node in undirected.nodes():
        if placed.get(node, 0) > max_placed:
            continue
        neighbours = set(undirected.neighbors(node))
        touched = sum(1 for members in cover.values() if neighbours & set(members))
        if total and touched / total >= touch_ratio:
            found.append((touched, node))
    return [node for _, node in sorted(found, key=lambda pair: -pair[0])]


def reattach(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    cover: Mapping[Any, Sequence[Any]],
    nodes: list[Any],
    *,
    null: str = 'degree',
    alpha: float = DEFAULT_ALPHA,
    correct: bool = True,
) -> tuple[dict[Any, list[Any]], dict[str, Any]]:
    """Add `nodes` to every community where they are attached more than the null expects.

    Existing memberships are never removed.

    Arguments:
        graph: The graph the cover was detected on.
        cover: Community id -> members. Not modified.
        nodes: Nodes to re-attach, such as those of :func:`connector_hubs`.
        null: ``'degree'`` or ``'er'``, as in :func:`attachment_pvalues`, recorded in the report.
        alpha: Significance level.
        correct: Apply Benjamini-Hochberg across the communities tested for each node.

    Returns:
        `(new_cover, report)`, the report recording `null`, `alpha`, `corrected`, and, per node, the
        communities added and how many were tested.

    """
    new_cover = {cid: list(members) for cid, members in cover.items()}
    report: dict[str, Any] = {
        'null': null,
        'alpha': alpha,
        'corrected': correct,
        'nodes': {},
    }

    for node in nodes:
        pvalues = attachment_pvalues(graph, cover, node, null=null)
        if not pvalues:
            report['nodes'][str(node)] = {'tested': 0, 'added': 0, 'communities': []}
            continue
        communities = list(pvalues)
        values = np.array([pvalues[c] for c in communities])
        keep = _benjamini_hochberg(values, alpha) if correct else values < alpha

        # `added` counts only communities the node was not already in
        # `memberships_after` counts every membership the node holds
        already = sum(1 for members in cover.values() if node in members)
        added = []
        for community, is_kept in zip(communities, keep, strict=True):
            if is_kept and node not in new_cover[community]:
                new_cover[community].append(node)
                added.append(community)
        report['nodes'][str(node)] = {
            'tested': len(communities),
            'already_placed': already,
            'added': len(added),
            'memberships_after': sum(1 for members in new_cover.values() if node in members),
            'significant': int(keep.sum()),
            'communities': [str(c) for c in added],
        }
    return new_cover, report
