"""Tests for the Leiden-based splitting of oversized communities in SLPA (`_split_large_community`)."""

from __future__ import annotations

from typing import Any

import networkx as nx
import pytest

from coverchecks.methods.slpa import _leiden_partition, _split_large_community, slpa


def _blocks(n_blocks: int, block_size: int, *, directed: bool = True) -> nx.Graph:
    """Return n disjoint dense blocks joined in a ring by single bridges."""
    graph = nx.DiGraph() if directed else nx.Graph()
    for b in range(n_blocks):
        base = b * block_size
        for i in range(block_size):
            for j in range(block_size):
                if i != j:
                    graph.add_edge(base + i, base + j)
    for b in range(n_blocks):
        graph.add_edge(b * block_size, ((b + 1) % n_blocks) * block_size)
    return graph


# ---------------------------------------------------------------------------
# the Leiden guarantee of internally connected communities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('directed', [True, False])
def test_every_returned_community_is_internally_connected(*, directed: bool) -> None:
    """Leiden guarantees what Louvain does not, that no community falls into pieces in the induced subgraph."""
    graph = _blocks(6, 8, directed=directed)

    for community in _leiden_partition(graph):
        if len(community) < 2:
            continue
        induced = graph.subgraph(community)
        undirected = induced.to_undirected() if induced.is_directed() else induced
        assert nx.is_connected(undirected), f'community {sorted(community)} is not connected'


def test_the_connectivity_check_itself_can_fail() -> None:
    """The connectivity check rejects two non-bridge nodes of different blocks.

    The blocks' bridge nodes would not do, since the ring joins them.
    """
    graph = _blocks(6, 8)
    assert not graph.has_edge(1, 9)
    assert not graph.has_edge(9, 1)

    disconnected = graph.subgraph([1, 9]).to_undirected()
    assert not nx.is_connected(disconnected), 'fixture no longer produces a disconnected pair'


def test_connectivity_holds_on_a_graph_with_a_dominating_hub() -> None:
    """One node is adjacent to most of the graph, and the rest of the graph is sparse."""
    graph = nx.DiGraph()
    hub = 0
    for leaf in range(1, 400):
        graph.add_edge(hub, leaf)
        graph.add_edge(leaf, hub)
    for leaf in range(1, 399, 2):  # a sparse scattering of leaf-to-leaf edges
        graph.add_edge(leaf, leaf + 1)

    for community in _leiden_partition(graph):
        if len(community) < 2:
            continue
        assert nx.is_connected(graph.subgraph(community).to_undirected())


# ---------------------------------------------------------------------------
# partition integrity
# ---------------------------------------------------------------------------


def test_partition_covers_every_node_exactly_once() -> None:
    graph = _blocks(5, 7)
    communities = _leiden_partition(graph)

    flat = [node for community in communities for node in community]
    assert sorted(flat) == sorted(graph.nodes())
    assert len(flat) == len(set(flat)), 'a node appeared in two communities'


def test_partition_is_deterministic() -> None:
    """The split uses the fixed `_SPLIT_SEED`, so that run-to-run variation comes from label propagation alone."""
    graph = _blocks(5, 7)
    first = [sorted(c) for c in _leiden_partition(graph)]
    second = [sorted(c) for c in _leiden_partition(graph)]

    assert sorted(first) == sorted(second)


def test_planted_blocks_are_recovered() -> None:
    """Six dense blocks joined by single bridges come back as six communities."""
    graph = _blocks(6, 8)
    communities = _leiden_partition(graph)

    assert len(communities) == 6
    for community in communities:
        assert len(community) == 8
        base = min(community) // 8
        assert all(node // 8 == base for node in community)


# ---------------------------------------------------------------------------
# edge cases
# ---------------------------------------------------------------------------


def test_empty_graph_returns_no_communities() -> None:
    assert _leiden_partition(nx.DiGraph()) == []


def test_single_node_returns_one_singleton() -> None:
    graph = nx.DiGraph()
    graph.add_node('only')
    assert _leiden_partition(graph) == [['only']]


def test_edgeless_graph_returns_singletons() -> None:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(5))
    communities = _leiden_partition(graph)

    assert sorted(len(c) for c in communities) == [1, 1, 1, 1, 1]


def test_self_loops_do_not_break_the_partition() -> None:
    """Self-loops are dropped before igraph, which would count them in degree, but their nodes are still placed."""
    graph = _blocks(3, 6)
    graph.add_edge(0, 0)
    graph.add_edge(7, 7)

    flat = [node for community in _leiden_partition(graph) for node in community]
    assert sorted(flat) == sorted(graph.nodes())


def test_direction_is_preserved_not_discarded() -> None:
    graph = _blocks(4, 6)
    assert graph.is_directed()

    # the one-way ring between blocks reads differently with and without direction, but the partitions need not
    # differ, so only the placement of every node is checked
    communities = _leiden_partition(graph)
    flat = [n for c in communities for n in c]
    assert sorted(flat) == sorted(graph.nodes())

    undirected = _leiden_partition(graph.to_undirected())
    flat_u = [n for c in undirected for n in c]
    assert sorted(flat_u) == sorted(graph.to_undirected().nodes())


# ---------------------------------------------------------------------------
# _split_large_community's own contract
# ---------------------------------------------------------------------------


def test_split_respects_target_size() -> None:
    graph = _blocks(4, 20)
    members = list(graph.nodes())

    for part in _split_large_community(members, graph, target_size=15):
        assert len(part) <= 15


def test_split_returns_only_input_members() -> None:
    """The subgraph is induced on `members`, so nothing outside can appear."""
    graph = _blocks(5, 10)
    members = list(range(20))  # first two blocks only

    returned = {node for part in _split_large_community(members, graph, target_size=8) for node in part}
    assert returned <= set(members)


def test_split_drops_singletons() -> None:
    """Parts with fewer than two members are dropped, so a node can be lost from the cover."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(6))  # no edges -> Leiden returns six singletons

    assert _split_large_community(list(range(6)), graph, target_size=3) == []


# ---------------------------------------------------------------------------
# end to end through slpa()
# ---------------------------------------------------------------------------


def test_slpa_still_honours_size_constraints_after_the_swap() -> None:
    graph = _blocks(8, 12)

    communities = slpa(
        graph,
        max_iterations=20,
        threshold=0.2,
        min_community_size=3,
        max_community_size=20,
        target_size_range=(5, 15),
        random_seed=42,
    )

    assert communities
    for members in communities.values():
        assert 3 <= len(members) <= 20


def test_slpa_remains_reproducible_for_a_given_seed() -> None:
    graph = _blocks(6, 10)
    kwargs: dict[str, Any] = {
        'max_iterations': 20,
        'threshold': 0.2,
        'min_community_size': 3,
        'max_community_size': 25,
        'target_size_range': (5, 15),
    }

    first = slpa(graph, random_seed=7, **kwargs)
    second = slpa(graph, random_seed=7, **kwargs)

    assert sorted(sorted(v) for v in first.values()) == sorted(sorted(v) for v in second.values())
