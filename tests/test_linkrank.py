"""Tests for LinkRank modularity (LQ).

`linkrank_modularity` evaluates each community in closed form, and the tests check it against an explicit
enumeration of all n^2 node pairs, teleportation terms included.
"""

import networkx as nx
import pytest

from coverchecks.metrics.linkrank_modularity import linkrank_modularity


def linkrank_pairwise_reference(  # noqa: C901, PLR0912
    graph: nx.DiGraph,
    communities: dict,
    alpha: float = 0.85,
) -> float:
    """Compute LQ by explicit O(n^2) pair enumeration."""
    if graph.number_of_nodes() == 0:
        return 0.0
    try:
        pagerank = nx.pagerank(graph, alpha=alpha)
    except (nx.PowerIterationFailedConvergence, ZeroDivisionError):
        return 0.0

    node_to_comm: dict = {}
    for comm_id, members in communities.items():
        for node in members:
            node_to_comm[node] = comm_id

    n_nodes = graph.number_of_nodes()
    total = 0.0

    for node_i in graph.nodes():
        if node_i not in node_to_comm:
            continue
        pi_i = pagerank.get(node_i, 0.0)
        out_degree = graph.out_degree(node_i)

        if out_degree == 0:
            for node_j in graph.nodes():
                if node_j in node_to_comm and node_to_comm[node_i] == node_to_comm[node_j]:
                    total += pi_i * ((1 - alpha) / n_nodes) - pi_i * pagerank.get(node_j, 0.0)
        else:
            successors = set(graph.successors(node_i))
            for node_j in successors:
                if node_j in node_to_comm and node_to_comm[node_i] == node_to_comm[node_j]:
                    total += pi_i * (alpha / out_degree + (1 - alpha) / n_nodes) - pi_i * pagerank.get(node_j, 0.0)
            for node_j in graph.nodes():
                if node_j in successors or node_j not in node_to_comm:
                    continue
                if node_to_comm[node_i] == node_to_comm[node_j]:
                    total += pi_i * ((1 - alpha) / n_nodes) - pi_i * pagerank.get(node_j, 0.0)

    return total


def two_blocks() -> nx.DiGraph:
    """Build two directed triangles joined by a single bridge."""
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)])
    return graph


# ---------------------------------------------------------------------------
# equivalence with the pairwise oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('seed', [1, 2, 3, 4])
def test_matches_pairwise_reference_on_random_graphs(seed: int) -> None:
    from coverchecks.methods.slpa import slpa  # noqa: PLC0415

    graph = nx.gnp_random_graph(70, 0.06, seed=seed, directed=True)
    communities = slpa(
        graph,
        max_iterations=20,
        threshold=0.2,
        min_community_size=3,
        max_community_size=35,
        target_size_range=(5, 20),
        random_seed=seed,
    )
    assert linkrank_modularity(graph, communities) == pytest.approx(
        linkrank_pairwise_reference(graph, communities),
        abs=1e-9,
    )


@pytest.mark.parametrize('alpha', [0.5, 0.85, 0.99])
def test_matches_reference_across_damping_factors(alpha: float) -> None:
    graph = two_blocks()
    communities = {0: [0, 1, 2], 1: [3, 4, 5]}
    assert linkrank_modularity(graph, communities, alpha=alpha) == pytest.approx(
        linkrank_pairwise_reference(graph, communities, alpha=alpha),
        abs=1e-9,
    )


def test_dangling_nodes_match_reference() -> None:
    """Dangling rows use (1-alpha)/n, not the standard 1/n, and the closed form keeps that."""
    graph = two_blocks()
    graph.add_node(99)  # no out-edges at all
    communities = {0: [0, 1, 2], 1: [3, 4, 5], 2: [99]}

    assert linkrank_modularity(graph, communities) == pytest.approx(
        linkrank_pairwise_reference(graph, communities),
        abs=1e-9,
    )


def test_self_loops_match_reference() -> None:
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 0), (0, 0)])
    communities = {0: [0, 1]}

    assert linkrank_modularity(graph, communities) == pytest.approx(
        linkrank_pairwise_reference(graph, communities),
        abs=1e-9,
    )


def test_members_absent_from_the_graph_are_ignored() -> None:
    """A member not in the graph must not inflate |S_c| in the closed form."""
    graph = two_blocks()
    with_ghost = {0: [0, 1, 2], 1: [3, 4, 5, 'ghost']}
    without = {0: [0, 1, 2], 1: [3, 4, 5]}

    assert linkrank_modularity(graph, with_ghost) == pytest.approx(
        linkrank_modularity(graph, without),
        abs=1e-12,
    )
    assert linkrank_modularity(graph, with_ghost) == pytest.approx(
        linkrank_pairwise_reference(graph, with_ghost),
        abs=1e-9,
    )


def test_unassigned_graph_nodes_match_reference() -> None:
    graph = two_blocks()
    communities = {0: [0, 1]}  # nodes 2-5 belong to nothing
    assert linkrank_modularity(graph, communities) == pytest.approx(
        linkrank_pairwise_reference(graph, communities),
        abs=1e-9,
    )


def test_overlapping_cover_matches_reference() -> None:
    """LQ collapses a cover to one membership per node, the last assignment winning, and both paths agree."""
    graph = two_blocks()
    communities = {0: [0, 1, 2], 1: [2, 3, 4, 5]}  # node 2 in both
    assert linkrank_modularity(graph, communities) == pytest.approx(
        linkrank_pairwise_reference(graph, communities),
        abs=1e-9,
    )


# ---------------------------------------------------------------------------
# behaviour
# ---------------------------------------------------------------------------


def test_good_partition_beats_a_scrambled_one() -> None:
    graph = two_blocks()
    good = linkrank_modularity(graph, {0: [0, 1, 2], 1: [3, 4, 5]})
    scrambled = linkrank_modularity(graph, {0: [0, 3], 1: [1, 4], 2: [2, 5]})
    assert good > scrambled


def test_undirected_graph_raises() -> None:
    with pytest.raises(ValueError, match='requires a directed graph'):
        linkrank_modularity(nx.Graph([(0, 1)]), {0: [0, 1]})  # ty: ignore[invalid-argument-type]


def test_empty_graph_is_zero() -> None:
    assert linkrank_modularity(nx.DiGraph(), {}) == 0.0


def test_empty_communities_is_zero() -> None:
    assert linkrank_modularity(two_blocks(), {}) == 0.0
