"""Chen, Kuzmin, and Szymanski's overlapping modularity density, as their ASONAM 2014 paper states it.

Every check compares `modularity_density_ov` with a literal transcription of the published equations (pp. 858--859,
Eqs. 18 and 19) that shares no code with it. The package collapses the density denominators algebraically, and the
transcription loops over node pairs as the formulas are printed. The crisp configuration is the one the authors
recommend (p. 861), with belonging coefficient :math:`1/O_i` (Eq. 6) and the product belonging function.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import networkx as nx
import pytest

from coverchecks.metrics.overlapping_modularity_density import modularity_density_ov


def _literal_qds_ov(graph: nx.Graph, cover: dict[Any, list[Any]]) -> float:
    """Return Eq. (19) exactly as printed, with f the product and crisp coefficients 1/O_i."""
    n_edges = graph.number_of_edges()
    memberships: dict[Any, int] = {}
    for members in cover.values():
        for node in set(members):
            memberships[node] = memberships.get(node, 0) + 1

    def coefficient(node: Any) -> float:
        return 1.0 / memberships[node]

    def adjacency(i: Any, j: Any) -> float:
        return 1.0 if graph.has_edge(i, j) else 0.0

    sets = {community: sorted(set(members), key=repr) for community, members in cover.items()}
    e_in = {c: 0.5 * sum(coefficient(i) * coefficient(j) * adjacency(i, j)
                         for i in members for j in members)
            for c, members in sets.items()}
    e_pair = {(c, c_prime): sum(coefficient(i) * coefficient(j) * adjacency(i, j)
                                for i in members for j in others)
              for c, members in sets.items() for c_prime, others in sets.items() if c != c_prime}
    total = 0.0
    for c, members in sets.items():
        internal_pairs = sum(coefficient(i) * coefficient(j)
                             for i in members for j in members if i != j)
        density = 2 * e_in[c] / internal_pairs if internal_pairs else 0.0
        out = sum(e_pair[c, c_prime] for c_prime in sets if c_prime != c)
        total += (e_in[c] / n_edges) * density
        total -= ((2 * e_in[c] + out) / (2 * n_edges) * density) ** 2
        for c_prime, others in sets.items():
            if c_prime == c:
                continue
            pair_pairs = sum(coefficient(i) * coefficient(j) for i in members for j in others)
            total -= (e_pair[c, c_prime] / (2 * n_edges)) * (e_pair[c, c_prime] / pair_pairs)
    return total


def test_on_a_partition_it_is_the_published_modularity_density() -> None:
    """On a partition Eq. (19) reduces to Eq. (18), and both are computed literally."""
    graph = nx.karate_club_graph()
    communities = nx.community.louvain_communities(graph, seed=1)
    cover = dict(enumerate(map(list, communities)))
    n_edges = graph.number_of_edges()
    expected = 0.0
    for members in map(set, communities):
        inside = sum(1 for u, v in combinations(sorted(members), 2) if graph.has_edge(u, v))
        out = sum(1 for u in members for v in graph[u] if v not in members)
        density = 2 * inside / (len(members) * (len(members) - 1))
        expected += (inside / n_edges) * density
        expected -= ((2 * inside + out) / (2 * n_edges) * density) ** 2
        for others in map(set, communities):
            if others == members:
                continue
            between = sum(1 for u in members for v in graph[u] if v in others)
            expected -= (between / (2 * n_edges)) * (between / (len(members) * len(others)))
    assert modularity_density_ov(graph, cover) == pytest.approx(expected, abs=1e-12)
    assert modularity_density_ov(graph, cover) == pytest.approx(_literal_qds_ov(graph, cover), abs=1e-12)


def test_an_overlapping_cover_matches_the_literal_equation() -> None:
    """Two triangles sharing node 2, the worked example of the EQ tests, under Eq. (19)."""
    graph = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)])
    cover = {0: [0, 1, 2], 1: [2, 3, 4]}
    assert modularity_density_ov(graph, cover) == pytest.approx(_literal_qds_ov(graph, cover), abs=1e-12)


def test_a_random_overlapping_cover_matches_the_literal_equation() -> None:
    graph = nx.gnp_random_graph(30, 0.2, seed=7)
    cover = {0: list(range(12)), 1: list(range(8, 22)), 2: list(range(18, 30)), 3: [0, 15, 29]}
    assert modularity_density_ov(graph, cover) == pytest.approx(_literal_qds_ov(graph, cover), abs=1e-12)


def test_a_directed_graph_is_read_as_its_undirected_view() -> None:
    directed = nx.gnp_random_graph(40, 0.15, seed=5, directed=True)
    cover = {0: list(range(25)), 1: list(range(15, 40))}
    assert modularity_density_ov(directed, cover) == pytest.approx(
        modularity_density_ov(directed.to_undirected(), cover))


def test_the_cover_of_singletons_scores_minus_one() -> None:
    """Every density is then 1 and only the split penalty remains, which sums to exactly 1."""
    graph = nx.gnp_random_graph(25, 0.25, seed=3)
    cover = {index: [node] for index, node in enumerate(graph)}
    assert modularity_density_ov(graph, cover) == pytest.approx(-1.0, abs=1e-12)


def test_the_one_community_cover_scores_its_density_times_one_minus_density() -> None:
    graph = nx.gnp_random_graph(20, 0.3, seed=11)
    n, m = graph.number_of_nodes(), graph.number_of_edges()
    density = 2 * m / (n * (n - 1))
    assert modularity_density_ov(graph, {0: list(graph)}) == pytest.approx(density - density**2, abs=1e-12)


def test_an_empty_graph_scores_zero() -> None:
    assert modularity_density_ov(nx.empty_graph(3), {0: [0, 1, 2]}) == 0.0
