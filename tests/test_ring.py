"""Tests for the ring-of-cliques resolution-limit probe.

The graph is built as Fortunato and Barthelemy specify, and the merged rival cover keeps every node.
"""

from __future__ import annotations

import pytest

from coverchecks.benchmarks.ring import CLIQUE_SIZE, pairwise_merged, ring_of_cliques


@pytest.mark.parametrize('n_cliques', [4, 6, 10, 16])
def test_the_ring_has_the_size_it_claims(n_cliques: int) -> None:
    graph, cover = ring_of_cliques(n_cliques)

    assert len(cover) == n_cliques
    assert graph.number_of_nodes() == n_cliques * CLIQUE_SIZE
    assert all(len(members) == CLIQUE_SIZE for members in cover.values())


def test_every_clique_is_complete_and_bidirectional() -> None:
    graph, cover = ring_of_cliques(6)

    for members in cover.values():
        for u in members:
            for v in members:
                assert u == v or graph.has_edge(u, v)


def test_the_ring_closes() -> None:
    """The last clique joins back to the first, so the graph is a ring and not a path."""
    graph, cover = ring_of_cliques(6)

    assert graph.has_edge(cover[5][0], cover[0][0])
    assert graph.has_edge(cover[0][0], cover[5][0])


def test_cliques_are_joined_by_exactly_one_reciprocal_edge() -> None:
    """Adjacent cliques share one reciprocal edge, which makes merging them indefensible."""
    graph, cover = ring_of_cliques(6)
    between = [
        (u, v)
        for u in cover[0]
        for v in cover[1]
        if graph.has_edge(u, v) or graph.has_edge(v, u)
    ]

    assert len(between) == 1


def test_merging_conserves_every_node() -> None:
    _, cover = ring_of_cliques(10)
    merged = pairwise_merged(cover)

    assert sorted(n for m in merged.values() for n in m) == sorted(n for m in cover.values() for n in m)
    assert len(merged) == len(cover) // 2


def test_an_odd_ring_is_refused() -> None:
    """An odd ring cannot be merged pairwise."""
    with pytest.raises(ValueError, match='even'):
        ring_of_cliques(7)


def test_a_ring_needs_three_cliques() -> None:
    with pytest.raises(ValueError, match='at least three'):
        ring_of_cliques(2)
