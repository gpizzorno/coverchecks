"""Tests for SLPA's published post-processing steps, available behind flags.

The implementation as run departs from Xie, Szymanski, and Liu (2011, p. 346) in two post-processing steps
(comparison paper, Appendix A.2). Every carrier of a label is grouped into one community, connected or not, and
nested communities are kept. Each published rule sits behind a flag whose default reproduces the as-run cover byte
for byte.

cdlib's `SLPA_nx` groups by label as this implementation does, so cdlib is an oracle for nested removal only. Its
nested-removal pass agrees with :func:`drop_nested_communities` on containment and keeps one of two identical
communities, differing only in which one.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pytest

from coverchecks.methods.slpa import drop_nested_communities, slpa, split_cover_into_components

NO_SIZE_LIMITS: dict[str, Any] = {'min_community_size': None, 'max_community_size': None, 'target_size_range': None}


def _two_triangles() -> nx.Graph:
    """Build two triangles with no edge between them."""
    graph = nx.Graph()
    graph.add_edges_from([('a', 'b'), ('b', 'c'), ('c', 'a'), ('x', 'y'), ('y', 'z'), ('z', 'x')])
    return graph


def _two_directed_cliques() -> nx.DiGraph:
    """Build two directed 5-cliques joined by one arc each way."""
    graph = nx.DiGraph()
    for clique in (['l0', 'l1', 'l2', 'l3', 'l4'], ['r0', 'r1', 'r2', 'r3', 'r4']):
        graph.add_edges_from((u, v) for u in clique for v in clique if u != v)
    graph.add_edge('l0', 'r0')
    graph.add_edge('r1', 'l1')
    return graph


def _member_sets(cover: dict[int, list]) -> list[list]:
    return sorted(sorted(members) for members in cover.values())


# ---------------------------------------------------------------------------
# the grouping rule as published, of connected nodes sharing a label
# ---------------------------------------------------------------------------


def test_components_grouping_splits_a_label_spanning_two_components() -> None:
    cover = {0: ['a', 'b', 'c', 'x', 'y', 'z']}
    split = split_cover_into_components(cover, _two_triangles())
    assert _member_sets(split) == [['a', 'b', 'c'], ['x', 'y', 'z']]


def test_components_grouping_makes_an_edgeless_carrier_a_singleton() -> None:
    """A member with no edge into its label group is a community of one, not uncovered."""
    graph = _two_triangles()
    graph.add_node('q')
    split = split_cover_into_components({0: ['a', 'b', 'c', 'q']}, graph)
    assert _member_sets(split) == [['a', 'b', 'c'], ['q']]


def test_components_grouping_leaves_a_connected_community_whole() -> None:
    split = split_cover_into_components({0: ['a', 'b', 'c']}, _two_triangles())
    assert _member_sets(split) == [['a', 'b', 'c']]


def test_components_are_weak_on_a_directed_graph() -> None:
    """`a -> b <- c` is weakly but not strongly connected and stays one community.

    The published rule is stated for undirected graphs, and strong connectivity would split a directed tree of
    replies into one community per node.
    """
    graph = nx.DiGraph([('a', 'b'), ('c', 'b')])
    split = split_cover_into_components({0: ['a', 'b', 'c']}, graph)
    assert _member_sets(split) == [['a', 'b', 'c']]


# ---------------------------------------------------------------------------
# nested removal as published, which leaves only maximal communities
# ---------------------------------------------------------------------------


def test_drop_nested_removes_strict_subsets_and_keeps_partial_overlap() -> None:
    cover = {0: ['a', 'b', 'c', 'd'], 1: ['b', 'c'], 2: ['c', 'd', 'e']}
    assert sorted(drop_nested_communities(cover)) == [0, 2]


def test_drop_nested_keeps_exactly_one_of_two_identical_communities() -> None:
    kept = drop_nested_communities({0: ['a', 'b'], 1: ['a', 'b']})
    assert list(kept) == [0]


def test_drop_nested_collapses_a_chain_to_its_maximal_community() -> None:
    cover = {0: ['a'], 1: ['a', 'b'], 2: ['a', 'b', 'c']}
    assert list(drop_nested_communities(cover)) == [2]


def test_drop_nested_judges_against_single_communities_not_unions() -> None:
    """Each community here is covered by the union of the other two, but nested in neither."""
    cover = {0: ['a', 'b'], 1: ['b', 'c'], 2: ['a', 'c']}
    assert sorted(drop_nested_communities(cover)) == [0, 1, 2]


def test_drop_nested_never_uncovers_a_node() -> None:
    """A member of a nested community is by definition a member of its container."""
    cover = {0: ['a', 'b', 'c'], 1: ['b', 'c'], 2: ['c'], 3: ['d', 'e'], 4: ['e']}
    kept = drop_nested_communities(cover)
    assert {node for members in kept.values() for node in members} == {'a', 'b', 'c', 'd', 'e'}


# ---------------------------------------------------------------------------
# the flags on slpa() itself, and the defaults of the as-run implementation
# ---------------------------------------------------------------------------


def test_defaults_reproduce_the_as_run_cover_exactly() -> None:
    """The flags only add a post-processing step, so their defaults leave the as-run cover unchanged."""
    graph = _two_directed_cliques()
    base = slpa(graph, max_iterations=20, threshold=0.1, random_seed=7, **NO_SIZE_LIMITS)
    explicit = slpa(graph, max_iterations=20, threshold=0.1, random_seed=7,
                    grouping='label', drop_nested=False, **NO_SIZE_LIMITS)
    assert base == explicit


def test_components_arm_returns_only_connected_communities() -> None:
    """Grouping by components gives connected communities end to end through `slpa()`."""
    graph = _two_directed_cliques()
    cover = slpa(graph, max_iterations=20, threshold=0.1, random_seed=7,
                 grouping='components', **NO_SIZE_LIMITS)
    for members in cover.values():
        assert nx.is_weakly_connected(graph.subgraph(members))


def test_published_arm_is_maximal_and_covers_every_node() -> None:
    """Grouping by components with nested removal is SLPA as published."""
    graph = _two_directed_cliques()
    cover = slpa(graph, max_iterations=20, threshold=0.1, random_seed=7,
                 grouping='components', drop_nested=True, **NO_SIZE_LIMITS)
    sets = {comm_id: set(members) for comm_id, members in cover.items()}
    for comm_id, members in sets.items():
        assert not any(other != comm_id and members <= sets[other] for other in sets)
    assert {node for members in sets.values() for node in members} == set(graph.nodes())


def test_unknown_grouping_is_refused() -> None:
    with pytest.raises(ValueError, match='grouping'):
        slpa(nx.DiGraph([('a', 'b')]), grouping='strong')
