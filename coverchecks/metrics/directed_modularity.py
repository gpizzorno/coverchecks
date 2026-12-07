"""Implementation of the directed modularity of Leicht and Newman (2008)."""

from __future__ import annotations

import networkx as nx

from coverchecks.metrics.covers import Cover


def directed_modularity(graph: nx.DiGraph, communities: Cover) -> float:  # noqa: C901
    """Calculate the directed modularity DQ of a cover of a directed graph.

    The measure of Leicht and Newman (2008), in the form used by Li (2019), is

        DQ = (1/m) * sum_c [ I_c - (c_out * c_in) / m ]

    where I_c is the number of arcs within community c, c_out and c_in are its members' total out- and
    in-degree, and m is the number of arcs. An undirected graph raises ValueError.

    Returns:
        DQ, or 0.0 on a graph with no arcs.

    """
    if not graph.is_directed():
        msg = 'Directed modularity requires a directed graph'
        raise ValueError(msg)

    m = graph.number_of_edges()
    if m == 0:
        return 0.0

    dq = 0.0

    for _comm_id, members in communities.items():
        if not members:
            continue

        member_set = set(members)

        # I_c, the arcs within the community
        internal_edges = 0
        for node in members:
            if node in graph:
                for neighbor in graph.successors(node):
                    if neighbor in member_set:
                        internal_edges += 1

        comm_out_degree = 0
        comm_in_degree = 0

        for node in members:
            if node in graph:
                comm_out_degree += graph.out_degree(node)
                comm_in_degree += graph.in_degree(node)

        expected = (comm_out_degree * comm_in_degree) / m
        actual = internal_edges

        dq += (actual - expected) / m

    return dq
