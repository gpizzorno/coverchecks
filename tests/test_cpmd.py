"""Tests for directed clique percolation (`coverchecks/methods/cpmd.py`, Palla et al. 2007).

The oracle is the definition itself, a brute force over every node order of every k-subset, on random digraphs with
double links. Where every link is double, CPMd is undirected CPM, and NetworkX's `k_clique_communities` is a second,
independent implementation.
"""

from __future__ import annotations

import itertools
import random

import networkx as nx
import pytest

from coverchecks.methods.cpmd import MIN_K, cpmd, cpmd_no_giant, directed_cliques, largest_clique, no_giant_k, percolate


def _random_digraph(seed: int, n: int, p: float, reciprocity: float) -> nx.DiGraph:
    rnd = random.Random(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    for a, b in itertools.combinations(range(n), 2):
        if rnd.random() < p:
            u, v = (a, b) if rnd.random() < 0.5 else (b, a)
            graph.add_edge(u, v)
            if rnd.random() < reciprocity:
                graph.add_edge(v, u)
    return graph


def _orderable(graph: nx.DiGraph, nodes: tuple[int, ...]) -> bool:
    """Return whether some order of `nodes` links every pair from the higher to the lower (p. 5)."""
    return any(all(graph.has_edge(order[i], order[j]) for i in range(len(order)) for j in range(i + 1, len(order)))
               for order in itertools.permutations(nodes))


def _brute_force(graph: nx.DiGraph, k: int) -> list[list[int]]:
    """Return CPMd's modules from the definition, directed k-cliques adjacent when they share k - 1 nodes (p. 7)."""
    skeleton = graph.to_undirected()
    cliques = [frozenset(c) for c in itertools.combinations(sorted(graph), k)
               if all(skeleton.has_edge(a, b) for a, b in itertools.combinations(c, 2)) and _orderable(graph, c)]
    adjacency = nx.Graph()
    adjacency.add_nodes_from(range(len(cliques)))
    for i, j in itertools.combinations(range(len(cliques)), 2):
        if len(cliques[i] & cliques[j]) == k - 1:
            adjacency.add_edge(i, j)
    return sorted(sorted(set().union(*(cliques[i] for i in part))) for part in nx.connected_components(adjacency))


def _modules(cover: dict[int, list]) -> list[list]:
    return sorted(sorted(members) for members in cover.values())


@pytest.mark.parametrize('seed', range(40))
@pytest.mark.parametrize('k', [3, 4, 5])
def test_matches_the_definition_by_brute_force(*, seed: int, k: int) -> None:
    """Every module equals the brute force over node orders, with and without double links."""
    n, p, reciprocity = random.Random(seed).choice([(14, 0.55, 0.3), (16, 0.5, 0.15), (12, 0.7, 0.5), (18, 0.45, 0.2)])
    graph = _random_digraph(seed, n, p, reciprocity)
    assert _modules(cpmd(graph, k)) == _brute_force(graph, k)


@pytest.mark.parametrize('seed', range(8))
@pytest.mark.parametrize('k', [3, 4, 5, 6])
def test_double_links_everywhere_give_undirected_cpm(*, seed: int, k: int) -> None:
    """Where every link is double, the modules are networkx's k-clique communities, from either input type."""
    undirected = nx.gnp_random_graph(40, 0.3, seed=seed)
    expected = sorted(sorted(c) for c in nx.community.k_clique_communities(undirected, k))
    assert _modules(cpmd(undirected, k)) == expected
    assert _modules(cpmd(nx.DiGraph(undirected), k)) == expected


def test_a_directed_cycle_is_not_a_clique_and_a_transitive_triangle_is() -> None:
    cycle = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    transitive = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    assert cpmd(cycle, 3) == {}
    assert _modules(cpmd(transitive, 3)) == [[0, 1, 2]]


def test_a_double_link_lets_a_cycle_be_ordered() -> None:
    """With 2 <-> 0 double, the order 2 > 0 > 1 links every pair downwards, so the triangle is a clique (pp. 6-7)."""
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)])
    assert _modules(cpmd(graph, 3)) == [[0, 1, 2]]


def test_percolation_needs_k_minus_one_shared_nodes() -> None:
    """Two transitive 4-cliques sharing three nodes percolate at k = 4, and two sharing two nodes stay apart."""
    def transitive(nodes: list[int]) -> list[tuple[int, int]]:
        return [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]

    joined = nx.DiGraph(transitive([0, 1, 2, 3]) + transitive([1, 2, 3, 4]))
    apart = nx.DiGraph(transitive([0, 1, 2, 3]) + transitive([2, 3, 4, 5]))
    assert _modules(cpmd(joined, 4)) == [[0, 1, 2, 3, 4]]
    assert _modules(cpmd(apart, 4)) == [[0, 1, 2, 3], [2, 3, 4, 5]]


def test_nodes_in_no_clique_are_left_out() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)])
    cover = cpmd(graph, 3)
    assert _modules(cover) == [[0, 1, 2]]
    assert not {3, 4} & {node for members in cover.values() for node in members}


def test_k_below_the_minimum_is_refused() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    with pytest.raises(ValueError, match='at least'):
        cpmd(graph, MIN_K - 1)
    with pytest.raises(ValueError, match='at least'):
        percolate([], MIN_K - 1)


def test_deterministic_and_numbered_by_smallest_member() -> None:
    graph = _random_digraph(3, 18, 0.45, 0.2)
    first = cpmd(graph, 3)
    assert first == cpmd(graph, 3)
    assert [min(members) for members in first.values()] == sorted(min(members) for members in first.values())


def test_largest_clique_bounds_the_modules() -> None:
    graph = _random_digraph(5, 16, 0.5, 0.3)
    top = largest_clique(graph)
    assert cpmd(graph, top)
    assert cpmd(graph, top + 1) == {}
    assert largest_clique(nx.DiGraph([(0, 1)])) == 0


def test_cliques_are_cached_per_graph_and_recomputed_for_another() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    other = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    assert directed_cliques(graph)[0] == [frozenset({0, 1, 2})]
    assert directed_cliques(other)[0] == []
    assert directed_cliques(graph, 4)[0] == []


def _transitive(nodes: list[int]) -> list[tuple[int, int]]:
    return [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]


def test_the_no_giant_rule_takes_the_smallest_k_without_a_giant_module() -> None:
    """At k = 3 a chain of triangles joins two 5-cliques into one module, and at k = 4 they are two equal modules.

    Each triangle of the chain shares an edge with the next, and the end ones an edge with a clique, all arcs
    running from the smaller label to the larger, so every triangle is a directed clique. One module is
    infinitely giant, so the rule of Palla et al. (2005, p. 817) passes over k = 3 and takes 4.
    """
    chain = [(3, 10), (4, 10), (4, 11), (10, 11), (5, 10), (5, 11), (6, 11)]
    graph = nx.DiGraph(_transitive([0, 1, 2, 3, 4]) + _transitive([5, 6, 7, 8, 9]) + chain)
    assert len(cpmd(graph, 3)) == 1
    assert no_giant_k(graph) == 4
    assert _modules(cpmd_no_giant(graph)) == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]


def test_the_no_giant_rule_falls_back_to_the_least_giant_k() -> None:
    """With one module at every k, every k is giant, and the tie goes to the smallest."""
    graph = nx.DiGraph(_transitive([0, 1, 2, 3, 4, 5]))
    assert no_giant_k(graph) == MIN_K
    assert no_giant_k(nx.DiGraph([(0, 1), (1, 2), (2, 0)])) is None
    assert cpmd_no_giant(nx.DiGraph([(0, 1), (1, 2), (2, 0)])) == {}
