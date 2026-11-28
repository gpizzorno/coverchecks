"""Shen et al.'s extended modularity EQ, as Xie et al. (2013, p. 7, Eq. 5) state it."""

from __future__ import annotations

import networkx as nx
import pytest

from coverchecks.metrics.extended_modularity import modularity_eq


def test_on_a_partition_it_is_newmans_modularity() -> None:
    graph = nx.karate_club_graph()
    communities = nx.community.louvain_communities(graph, seed=1)
    cover = dict(enumerate(map(list, communities)))
    assert modularity_eq(graph, cover) == pytest.approx(nx.community.modularity(graph, communities, weight=None))


def test_a_directed_graph_is_read_as_its_undirected_view() -> None:
    directed = nx.gnp_random_graph(40, 0.15, seed=5, directed=True)
    cover = {0: list(range(20)), 1: list(range(20, 40))}
    assert modularity_eq(directed, cover) == pytest.approx(modularity_eq(directed.to_undirected(), cover))


def test_an_overlapping_node_is_weighted_by_its_membership_count() -> None:
    """Two triangles sharing node 2: every edge internal, node 2 in both communities (O = 2)."""
    graph = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)])
    cover = {0: [0, 1, 2], 1: [2, 3, 4]}
    m = 6
    degree = {0: 2, 1: 2, 2: 4, 3: 2, 4: 2}
    memberships = {0: 1, 1: 1, 2: 2, 3: 1, 4: 1}
    expected = 0.0
    for members in cover.values():
        for v in members:
            for w in members:
                a = 1.0 if graph.has_edge(v, w) else 0.0
                expected += (a - degree[v] * degree[w] / (2 * m)) / (memberships[v] * memberships[w])
    assert modularity_eq(graph, cover) == pytest.approx(expected / (2 * m))


def test_an_empty_graph_scores_zero() -> None:
    assert modularity_eq(nx.empty_graph(3), {0: [0, 1, 2]}) == 0.0
