"""Implementation of the overlapping modularity of Nicosia et al. (2009)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import networkx as nx

from coverchecks.metrics.covers import Cover, comms_dict_to_nodes

# the forms of Nicosia's `F` implemented in this module
BELONGING_FORMS = ('product', 'logistic')


def _belonging_factor(belonging: str) -> Callable[[float], float]:
    """Return the per-node factor g, where F(a_i, a_j) = g(a_i) * g(a_j).

    The product is the first form suggested by Nicosia et al. (2009), and the logistic is that of
    Gregory (2010), at steepness 30.

    Arguments:
        belonging: one of :data:`BELONGING_FORMS`.

    Returns:
        The per-node factor.

    Raises:
        ValueError: on any other name.

    """
    if belonging == 'product':
        return lambda value: value
    if belonging == 'logistic':
        return lambda value: 1.0 / (1.0 + math.exp(-(60.0 * value - 30.0)))
    msg = f'unknown belonging form {belonging!r}. Choose from {", ".join(BELONGING_FORMS)}'
    raise ValueError(msg)


def modularity_ov(
    graph: nx.Graph | nx.DiGraph,
    communities: Cover,
    belonging: str = 'product',
) -> float:
    """Return the overlapping directed modularity Q_ov of Nicosia et al. (2009, Eq. 15).

    Node `i` belongs to each of its communities with coefficient `a_ic = 1/|memberships(i)|`, and
    to no other. An edge's belonging to community `c` is `F(a_ic, a_jc)`, and the null model weights
    the expected edge by the *mean* belonging over the whole node set (Eqs. 13-14), not by the edge's
    own value::

        beta_out[i,c] = (1/|V|) sum_{j in V} F(a_ic, a_jc)
        beta_in[j,c]  = (1/|V|) sum_{i in V} F(a_ic, a_jc)

        Q_ov = (1/m) sum_c sum_{i,j in V} [ F(a_ic,a_jc) A_ij - beta_out[i,c] k_i^out beta_in[j,c] k_j^in / m ]

    Since `F` is a product of per-node terms, the null model factorizes. With `g_ic = g(a_ic)` and
    `Gbar_c` its mean over all nodes::

        Q_ov = (1/m) sum_c [ sum_{(i,j) in E, both in c} g_ic g_jc - (Gbar_c^2 / m) (sum_i g_ic k_i^out)(sum_j g_jc k_j^in) ]

    and, since `g_ic = 0` outside `c` for the product form, every sum runs over members only.

    Arguments:
        graph: NetworkX graph. Undirected input counts as two arcs per edge.
        communities: Dict mapping community ID -> list of node IDs.
        belonging: Form of `F`, 'product' (`F = a_ic * a_jc`) or 'logistic' (Gregory 2010).

    Returns:
        Q_ov, zero when one community holds every node.

    """
    if belonging not in {'product', 'logistic'}:
        msg = f"belonging must be 'product' or 'logistic', got {belonging!r}"
        raise ValueError(msg)

    n_nodes = graph.number_of_nodes()
    if not communities or n_nodes == 0:
        return 0.0

    directed = graph.is_directed()
    # an undirected edge is two arcs
    m_arcs = graph.number_of_edges() * (1 if directed else 2)
    if m_arcs == 0:
        return 0.0

    out_degree = dict(graph.out_degree()) if directed else dict(graph.degree())  # ty: ignore[missing-attribute]
    in_degree = dict(graph.in_degree()) if directed else dict(graph.degree())  # ty: ignore[missing-attribute]

    node_to_comms = comms_dict_to_nodes(communities)
    alpha: dict[Any, float] = {node: (1.0 / len(comms) if comms else 0.0) for node, comms in node_to_comms.items()}

    g = _belonging_factor(belonging)

    # non-members are dropped explicitly
    # the logistic's g(0) is not exactly zero
    total = 0.0
    for members in communities.values():
        member_set = {node for node in members if node in graph}
        if not member_set:
            continue

        g_value = {node: g(alpha.get(node, 0.0)) for node in member_set}

        actual = 0.0
        for node in member_set:
            neighbours = graph.successors(node) if directed else graph.neighbors(node)  # ty: ignore[missing-attribute]
            for other in neighbours:
                if other in member_set:
                    actual += g_value[node] * g_value[other]
        g_bar = sum(g_value.values()) / n_nodes
        sum_out = sum(g_value[node] * out_degree[node] for node in member_set)
        sum_in = sum(g_value[node] * in_degree[node] for node in member_set)
        expected = (g_bar * g_bar / m_arcs) * sum_out * sum_in

        total += actual - expected

    return total / m_arcs
