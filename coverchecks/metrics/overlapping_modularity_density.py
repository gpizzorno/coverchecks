"""Implementation of the overlapping modularity density of Chen, Kuzmin, and Szymanski (2014)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx


def _belonging_edge_weights(
    edges: list[tuple[Any, Any]],
    member_of: Mapping[Any, set[Any]],
) -> tuple[Counter, Counter]:
    """Accumulate each edge's product-belonging weight into its internal and cross-community sums.

    `internal[c]` collects :math:`|E_c^{in}|`, and `cross[c, c']` collects :math:`|E_{c,c'}|`, with
    each edge added under both orders of its community pair.
    """
    internal: Counter[Any] = Counter()
    cross: Counter[tuple[Any, Any]] = Counter()
    for u, v in edges:
        if u not in member_of or v not in member_of:
            continue
        weight = 1.0 / (len(member_of[u]) * len(member_of[v]))
        for c in member_of[u]:
            for c_prime in member_of[v]:
                if c == c_prime:
                    internal[c] += weight  # ty: ignore[invalid-assignment]
                else:
                    cross[c, c_prime] += weight  # ty: ignore[invalid-assignment]
                    cross[c_prime, c] += weight  # ty: ignore[invalid-assignment]
    return internal, cross


def modularity_density_ov(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> float:
    r"""Return the overlapping modularity density of Chen, Kuzmin, and Szymanski (2014) on the undirected view.

    .. math::  Q_{ds}^{ov} = \sum_c \left[ \frac{|E_c^{in}|}{|E|} d_c
                   - \left( \frac{2|E_c^{in}| + |E_c^{out}|}{2|E|} d_c \right)^2
                   - \sum_{c' \ne c} \frac{|E_{c,c'}|}{2|E|} d_{c,c'} \right]

    defined by their Eqs. 16 and 19, where :math:`d_c` is the belonging-weighted internal density
    of community `c` and :math:`d_{c,c'}` the density between two communities. Every term weights an
    edge by the *product* of its endpoints' belonging coefficients, each :math:`1/O_i` for a node in
    :math:`O_i` communities (Eq. 6). On a partition it is their modularity density :math:`Q_{ds}`
    (Eq. 18).

    Where the definition is silent, a singleton takes :math:`d_c = 0`, and the pair-density
    denominator :math:`\sum_{i \in c, j \in c'} a_{i,c} a_{j,c'}` keeps the :math:`i = j` terms of
    nodes shared by the two communities. Nodes in no community contribute nothing, and directed input
    is symmetrized as in :func:`modularity_eq`.

    Returns:
        :math:`Q_{ds}^{ov}`, or 0.0 on a graph with no edges.

    """
    undirected = graph.to_undirected() if graph.is_directed() else graph
    edges = [(u, v) for u, v in undirected.edges() if u != v]
    n_edges = len(edges)
    if not n_edges:
        return 0.0
    members_of_community = {community: set(members) for community, members in cover.items()}
    member_of: dict[Any, set[Any]] = defaultdict(set)
    for community, members in members_of_community.items():
        for node in members:
            member_of[node].add(community)
    # the density denominators reduce to node sums, S_c^2 - T_c within c and S_c S_c' between c and c'
    strength = {
        community: sum(1.0 / len(member_of[node]) for node in members)
        for community, members in members_of_community.items()
    }
    strength_sq = {
        community: sum(1.0 / len(member_of[node]) ** 2 for node in members)
        for community, members in members_of_community.items()
    }
    internal, cross = _belonging_edge_weights(edges, member_of)
    outgoing: Counter[Any] = Counter()
    for (c, _c_prime), weight in cross.items():
        outgoing[c] += weight
    total = 0.0
    for community in members_of_community:
        pairs = strength[community] ** 2 - strength_sq[community]
        density = 2 * internal[community] / pairs if pairs > 0 else 0.0
        total += (internal[community] / n_edges) * density
        total -= ((2 * internal[community] + outgoing[community]) / (2 * n_edges) * density) ** 2
    for (c, c_prime), weight in cross.items():
        total -= (weight / (2 * n_edges)) * (weight / (strength[c] * strength[c_prime]))
    return total
