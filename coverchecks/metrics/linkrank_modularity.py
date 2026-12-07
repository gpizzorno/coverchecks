"""Implementation of the LinkRank modularity of Kim et al. (2010)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx

from coverchecks.metrics.covers import Cover


def linkrank_modularity(  # noqa: C901
    graph: nx.DiGraph,
    communities: Cover,
    alpha: float = 0.85,
) -> float:
    """Calculate the LinkRank modularity LQ of a cover of a directed graph.

    The measure of Kim et al. (2010), in the form used by Li (2019), is

        LQ = sum_ij [ L_ij - pi_i * pi_j ] * delta(c_i, c_j)

    where pi_i is node i's PageRank, G_ij the Google matrix, L_ij = pi_i * G_ij, and delta(c_i, c_j) is 1
    when i and j share a community. With S_c a community's nodes and P_c their total PageRank, each
    community's term is evaluated in closed form,

        LQ_c = alpha * sum_{i in S_c, k_i^out > 0} pi_i * |succ(i) & S_c| / k_i^out
               + (1 - alpha) * |S_c| * P_c / n
               - P_c^2

    LQ is defined for partitions, so a node in several communities keeps only the last one met.
    Dangling nodes teleport with weight ``(1 - alpha) / n``, not the ``1 / n`` of the standard Google
    matrix.

    Arguments:
        graph: NetworkX directed graph
        communities: Dict mapping community ID -> list of node IDs
        alpha: PageRank damping factor

    Returns:
        LQ, or 0.0 on an empty graph or when PageRank does not converge.

    """
    if not graph.is_directed():
        msg = 'LinkRank modularity requires a directed graph'
        raise ValueError(msg)

    if graph.number_of_nodes() == 0:
        return 0.0

    try:
        pagerank = nx.pagerank(graph, alpha=alpha)
    except (nx.PowerIterationFailedConvergence, ZeroDivisionError):
        return 0.0

    # node to community, the last assignment winning
    node_to_comm: dict[str, int] = {}
    for comm_id, members in communities.items():
        for node in members:
            node_to_comm[node] = comm_id

    # members absent from the graph must not inflate |S_c|
    members_by_comm: defaultdict[int, list[Any]] = defaultdict(list)
    for node, comm_id in node_to_comm.items():
        if node in graph:
            members_by_comm[comm_id].append(node)

    n_nodes = graph.number_of_nodes()
    lq = 0.0

    for members in members_by_comm.values():
        member_set = set(members)
        pagerank_sum = sum(pagerank.get(node, 0.0) for node in members)

        # alpha * sum over internal edges of pi_i / k_i^out
        internal = 0.0
        for node_i in members:
            out_degree = graph.out_degree(node_i)
            if out_degree == 0:  # a dangling node only teleports, handled below
                continue
            internal_successors = sum(1 for node_j in graph.successors(node_i) if node_j in member_set)
            if internal_successors:
                internal += pagerank.get(node_i, 0.0) * internal_successors / out_degree

        lq += alpha * internal + (1 - alpha) * len(members) * pagerank_sum / n_nodes - pagerank_sum**2

    return lq
