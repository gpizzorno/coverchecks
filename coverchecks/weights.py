"""Module defining how edge weights are presented to methods."""

from __future__ import annotations

import random
from typing import cast

import networkx as nx

# the views `weight_view` accepts, in the order the experiments read them
WEIGHT_MODES = ('none', 'real', 'permuted', 'constant')


# each view is built in the input's own class, directed or not, so each function is generic in it
def strip_weights[GraphT: nx.Graph](graph: GraphT) -> GraphT:
    """Return a copy with every `weight` attribute removed."""
    # the input's own class, since an undirected graph must not come back directed
    stripped = graph.__class__()
    stripped.add_nodes_from(graph.nodes(data=True))
    for source, target, data in graph.edges(data=True):
        stripped.add_edge(source, target, **{k: v for k, v in data.items() if k != 'weight'})
    return stripped


def permute_weights[GraphT: nx.Graph](graph: GraphT, seed: int) -> GraphT:
    """Return a copy whose `weight` values are shuffled across edges.

    The two arcs of a reciprocal pair are permuted independently, and an edge
    with no `weight` is left without one.

    Arguments:
        graph: the weighted graph to shuffle.
        seed: fixes the permutation.

    Returns:
        A copy with the same nodes, the same edges, and the same multiset of weights.

    """
    rng = random.Random(seed)
    weighted_edges = [(u, v) for u, v, data in graph.edges(data=True) if 'weight' in data]
    values = [graph[u][v]['weight'] for u, v in weighted_edges]
    rng.shuffle(values)
    shuffled = dict(zip(weighted_edges, values, strict=True))

    permuted = graph.__class__()
    permuted.add_nodes_from(graph.nodes(data=True))
    for source, target, data in graph.edges(data=True):
        updated = dict(data)
        if (source, target) in shuffled:
            updated['weight'] = shuffled[(source, target)]
        permuted.add_edge(source, target, **updated)
    return permuted


def has_weights(graph: nx.Graph | nx.DiGraph) -> bool:
    """Report whether any edge of `graph` carries a `weight` attribute."""
    return any('weight' in data for _, _, data in graph.edges(data=True))


def constant_weights[GraphT: nx.Graph](graph: GraphT, value: float = 1.0) -> GraphT:
    """Return a copy in which every edge carries the same weight.

    Unlike :func:`permute_weights`, an edge with no weight is given one, and the graph's own
    attributes are copied.

    Arguments:
        graph: the graph to flatten.
        value: the weight every edge carries.

    Returns:
        A copy with the same nodes and edges, every edge weighted `value`.

    """
    flat = graph.__class__()
    flat.add_nodes_from(graph.nodes(data=True))
    for source, target, data in graph.edges(data=True):
        flat.add_edge(source, target, **{**data, 'weight': value})
    flat.graph.update(graph.graph)
    return flat


def weight_view[GraphT: nx.Graph](
    graph: GraphT,
    mode: str,
    seed: int | None = None,
) -> tuple[GraphT, str | None]:
    """Return a view of the graph under a weight mode.

    ``none`` strips the weights, ``real`` keeps them, ``permuted`` shuffles them
    across edges, and ``constant`` sets every weight to 1.0.

    Arguments:
        graph: the dataset as loaded, weights included where it has them.
        mode: one of :data:`WEIGHT_MODES`.
        seed: the permutation seed, required for ``permuted``.

    Returns:
        ``(view, attribute)``, the graph to detect on and ``'weight'`` or None for the method's
        weight argument. ``real``, and ``none`` on a graph without weights, return the input graph
        itself, not a copy.

    Raises:
        ValueError: on an unknown mode, or a seed given or missing where it should not be.

    """
    if mode not in WEIGHT_MODES:
        msg = f'weight mode must be one of {WEIGHT_MODES}, got {mode!r}'
        raise ValueError(msg)
    if (mode == 'permuted') != (seed is not None):
        msg = (
            f'weight mode {mode!r} takes a permutation seed'
            if mode == 'permuted'
            else f'weight mode {mode!r} takes no permutation seed, got {seed!r}'
        )
        raise ValueError(msg)
    if mode == 'none':
        # a graph with no weights is not copied, since a copy reorders its predecessor lists
        # and ego-splitting's neighbourhoods depend on that order
        return (strip_weights(graph) if has_weights(graph) else graph), None
    if mode == 'real':
        return graph, 'weight'
    if mode == 'permuted':
        return permute_weights(graph, cast(int, seed)), 'weight'
    return constant_weights(graph), 'weight'
