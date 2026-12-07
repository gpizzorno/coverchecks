"""Implementation of the extended modularity of Shen et al. (2009)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx


def modularity_eq(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> float:
    r"""Return the extended modularity EQ of Shen et al. (2009, Eq. 2) on the graph's undirected view.

    .. math::  EQ = \frac{1}{2m} \sum_c \sum_{v, w \in c} \frac{1}{O_v O_w}
                   \left( A_{vw} - \frac{k_v k_w}{2m} \right)

    where :math:`O_v` is the number of communities holding `v`. On a partition it is Newman's modularity.
    Nodes in no community contribute nothing, and directed input is symmetrized, an arc in either direction
    making one undirected edge.

    Returns:
        EQ, or 0.0 on a graph with no edges.

    """
    undirected = graph.to_undirected() if graph.is_directed() else graph
    edges = [(u, v) for u, v in undirected.edges() if u != v]
    twice_m = 2 * len(edges)
    if not twice_m:
        return 0.0
    degree: Counter[Any] = Counter()
    for u, v in edges:
        degree[u] += 1
        degree[v] += 1
    member_of: dict[Any, set[Any]] = defaultdict(set)
    for community, members in cover.items():
        for node in members:
            member_of[node].add(community)
    # each edge adds 1/(O_u O_v) to every community shared by its endpoints
    internal: Counter[Any] = Counter()
    for u, v in edges:
        shared = member_of.get(u, set()) & member_of.get(v, set())
        if shared:
            weight = 1.0 / (len(member_of[u]) * len(member_of[v]))
            for community in shared:
                internal[community] += weight  # ty: ignore[invalid-assignment]
    total = 0.0
    for community, members in cover.items():
        weighted_degree = sum(degree[v] / len(member_of[v]) for v in set(members))
        total += 2 * internal[community] - weighted_degree**2 / twice_m
    return total / twice_m
