"""Tests for the DLPA edge-weighting formula from Li (2019)."""

import networkx as nx
import pytest

from coverchecks.methods.slpa import compute_dlpa_edge_weight, slpa


def test_dlpa_edge_weight_matches_paper_figure_1_low_flow() -> None:
    """The arc B->A of Li's (2019) Figure 1 weighs 1 - (1*1)/(4*4) = 15/16.

    B has out-degree 1 and degree 4, and A in-degree 1 and degree 4. An arc A->B would raise both degrees to 5 and the
    weight to 0.96.
    """
    graph = nx.DiGraph()
    graph.add_edges_from([('X1', 'B'), ('X2', 'B'), ('X3', 'B')])  # B: in-degree 3
    graph.add_edge('B', 'A')  # B: out-degree 1 -> A: in-degree 1
    graph.add_edges_from([('A', 'Y1'), ('A', 'Y2'), ('A', 'Y3')])  # A: out-degree 3

    assert graph.out_degree('B') == 1
    assert graph.degree('B') == 4
    assert graph.in_degree('A') == 1
    assert graph.degree('A') == 4

    assert compute_dlpa_edge_weight('B', 'A', graph) == pytest.approx(15 / 16)


def test_dlpa_edge_weight_matches_paper_figure_1_high_flow() -> None:
    """The arc A'->B' of Li's (2019) Figure 1 weighs 1 - (3*3)/(4*4) = 7/16."""
    graph = nx.DiGraph()
    graph.add_edge('Z', "A'")  # A': in-degree 1
    graph.add_edges_from([("A'", "B'"), ("A'", 'W1'), ("A'", 'W2')])  # A': out-degree 3
    graph.add_edges_from([('V1', "B'"), ('V2', "B'")])  # B': in-degree 3 (incl. A')
    graph.add_edge("B'", 'Z')  # B': out-degree 1

    assert graph.out_degree("A'") == 3
    assert graph.degree("A'") == 4
    assert graph.in_degree("B'") == 3
    assert graph.degree("B'") == 4

    assert compute_dlpa_edge_weight("A'", "B'", graph) == pytest.approx(7 / 16)


def test_counter_flow_edges_outweigh_with_flow_edges() -> None:
    """An arc from a mostly sending node to a mostly receiving node weighs less than the reverse arc.

    The weight is 1 - (the source's out-fraction) * (the target's in-fraction).
    """
    graph = nx.DiGraph()
    # sender has mostly out-edges, and receiver mostly in-edges
    for i in range(3):
        graph.add_edge('sender', f'out_{i}')
        graph.add_edge(f'in_{i}', 'receiver')
    graph.add_edge('feeder', 'sender')  # sender still has one in-edge
    graph.add_edge('receiver', 'drain')  # receiver still has one out-edge

    with_flow = compute_dlpa_edge_weight('sender', 'receiver', graph)
    counter_flow = compute_dlpa_edge_weight('receiver', 'sender', graph)

    assert with_flow < counter_flow
    # sender: out 3/4, receiver: in 3/4  ->  1 - 9/16
    assert with_flow == pytest.approx(7 / 16)
    # receiver: out 1/4, sender: in 1/4  ->  1 - 1/16
    assert counter_flow == pytest.approx(15 / 16)


def test_undirected_graph_returns_uniform_weight() -> None:
    """DLPA weighting is undefined without direction, so the weight falls back to 1.0."""
    graph = nx.Graph()
    graph.add_edges_from([('a', 'b'), ('b', 'c'), ('c', 'a')])

    for source, target in graph.edges():
        assert compute_dlpa_edge_weight(source, target, graph) == 1.0


@pytest.mark.parametrize(
    ('source', 'target'),
    [('isolated', 'a'), ('a', 'isolated')],
)
def test_zero_degree_endpoint_returns_zero(source: str, target: str) -> None:
    """A zero-degree endpoint would divide by zero, so the guard returns 0.0."""
    graph = nx.DiGraph()
    graph.add_edges_from([('a', 'b'), ('b', 'c')])
    graph.add_node('isolated')

    assert compute_dlpa_edge_weight(source, target, graph) == 0.0


def test_weight_is_always_a_probability() -> None:
    """Every arc's weight on a random directed graph lies in [0, 1]."""
    graph = nx.gnp_random_graph(60, 0.08, seed=42, directed=True)

    weights = [compute_dlpa_edge_weight(u, v, graph) for u, v in graph.edges()]
    assert weights, 'expected a non-empty edge set'
    assert all(0.0 <= w <= 1.0 for w in weights)


def test_slpa_accepts_dlpa_weights_and_finds_planted_communities() -> None:
    """With DLPA weights, SLPA places every node of two six-node cliques joined by one arc."""
    graph = nx.DiGraph()
    for base in (0, 10):
        for i in range(6):
            for j in range(6):
                if i != j:
                    graph.add_edge(base + i, base + j)
    graph.add_edge(5, 10)  # the one arc between the two cliques

    communities = slpa(
        graph,
        max_iterations=20,
        threshold=0.1,
        min_community_size=3,
        max_community_size=10,
        target_size_range=(4, 8),
        use_dlpa_weights=True,
        random_seed=42,
    )

    assert communities, 'DLPA-weighted SLPA returned no communities'
    assert all(len(members) >= 3 for members in communities.values())
    covered = {node for members in communities.values() for node in members}
    assert covered == set(graph.nodes())
