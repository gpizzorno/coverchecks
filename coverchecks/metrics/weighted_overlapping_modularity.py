"""Implementation of weighted overlapping modularity (Kumar and Dohare, 2019), and its directed form (Kumar et al., 2025)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx

from coverchecks.metrics.covers import Cover


def _community_strengths(
    graph: nx.Graph | nx.DiGraph,
    members: set[Any],
    weight: str | None,
) -> tuple[float, float, float]:
    """Return `(s_in, s_out, internal)` for one community.

    `s_in` and `s_out` are the members' total in- and out-strength over the *whole* graph, and
    `internal` is `sum_{u,v in C} W(u,v)`. On an undirected graph the two strengths coincide and
    every internal edge counts twice, a requirement of Kumar and Dohare's definition.
    """
    if isinstance(graph, nx.DiGraph):
        s_in = float(sum(d for _, d in graph.in_degree(members, weight=weight)))
        s_out = float(sum(d for _, d in graph.out_degree(members, weight=weight)))
    else:
        total = float(sum(d for _, d in graph.degree(members, weight=weight)))
        s_in = s_out = total

    internal = 0.0
    for node in members:
        for neighbour in graph.successors(node) if graph.is_directed() else graph.neighbors(node):  # ty: ignore[missing-attribute]
            if neighbour in members:
                internal += float(graph[node][neighbour].get(weight, 1.0)) if weight else 1.0
    return s_in, s_out, internal


def modularity_dwo(
    graph: nx.Graph | nx.DiGraph,
    communities: Cover,
    weight: str | None = None,
) -> float:
    """Return the directed weighted overlapping modularity Q_dwo of Kumar et al. (2025, Eq. 12).

    It replaces the internal-cohesion term of Kumar and Dohare's (2019) Q_wo with a directional one::

        Q_dwo(K) = (1/|K|) sum_C [ 1 - (sum_{v in C} |m_v|) / (|C|.|K|) ] . lambda_C

        lambda_C = (1/2) . ( 1/s^-(C) + 1/s^+(C) ) . sum_{u,v in C} W(u,v)

    where `m_v` is the set of communities holding node `v`, and `s^-(C)` and `s^+(C)` are the total
    in- and out-strength of `C`'s members over the whole graph. The first factor penalizes overlap,
    and `lambda_C`, in [0, 1], is the mean of the shares of `C`'s in-strength and out-strength that
    stay internal.

    Arguments:
        graph: The graph used to compute the cover.
        communities: Community ID -> member list. Members absent from the graph are ignored.
        weight: Edge attribute holding the weight, or None to treat every edge as weight 1.

    Returns:
        Q_dwo, or 0.0 for an empty cover.

    """
    return _kumar_modularity(graph, communities, weight, directed=True)


def modularity_wo(
    graph: nx.Graph | nx.DiGraph,
    communities: Cover,
    weight: str | None = None,
) -> float:
    """Return the weighted overlapping modularity Q_wo of Kumar and Dohare (2019, p. 1354, Eq. 2).

    The undirected ancestor of :func:`modularity_dwo`::

        Q_wo(K) = (1/|K|) sum_C [ 1 - (sum_{v in C} |m_v|) / (|C|.|K|) ] . d_int(C) / d(C)

    with `d_int(C) = sum_{u,v in C} W(u,v)` and `d(C) = sum_{u in C, v in V} W(u,v)`. On a graph
    with a reciprocal of equal weight for every edge, it equals Q_dwo exactly.
    """
    return _kumar_modularity(graph, communities, weight, directed=False)


def _kumar_modularity(
    graph: nx.Graph | nx.DiGraph,
    communities: Cover,
    weight: str | None,
    *,
    directed: bool,
) -> float:
    """Compute Q_dwo or Q_wo."""
    cover = {cid: {n for n in members if n in graph} for cid, members in communities.items()}
    cover = {cid: members for cid, members in cover.items() if members}
    if not cover:
        return 0.0

    n_communities = len(cover)
    memberships: Counter[Any] = Counter()
    for members in cover.values():
        memberships.update(members)

    total = 0.0
    for members in cover.values():
        # the overlap penalty
        membership_sum = sum(memberships[node] for node in members)
        overlap_factor = 1.0 - membership_sum / (len(members) * n_communities)

        s_in, s_out, internal = _community_strengths(graph, members, weight)
        if directed:
            # lambda_C (Eq. 11), with a zero strength implying no internal arcs
            cohesion = 0.0 if s_in <= 0 or s_out <= 0 else 0.5 * (1 / s_in + 1 / s_out) * internal
        else:
            cohesion = 0.0 if s_out <= 0 else internal / s_out

        total += overlap_factor * cohesion

    return total / n_communities
