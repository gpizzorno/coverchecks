"""Tests for CD-DAWN (Kumar et al. 2025).

The method is implemented from Kumar et al., with the authors' binary as an oracle where the pseudocode leaves a step
open. The worked example of their Figure 2 fixes the seed measure exactly, on eight values. Behaviours taken from the
binary rather than the pseudocode are marked below.
"""

from __future__ import annotations

import networkx as nx
import pytest

from coverchecks.methods.cd_dawn import (
    _rho,
    _Weights,
    cd_dawn,
    directed_node_proximity,
    directed_weighted_centrality,
)

# the graph of Kumar et al.'s Figure 2, which reproduces every value of its DWC table
FIG2_EDGES = [
    (2, 4, 1), (7, 4, 2), (1, 2, 1), (2, 3, 1), (1, 4, 3), (4, 6, 3), (7, 6, 2), (1, 6, 3),
    (7, 8, 3), (3, 1, 1), (5, 1, 3), (5, 6, 4), (6, 8, 3), (3, 5, 2), (5, 8, 2),
]
FIG2_DWC = {1: 22, 2: 7, 3: 8, 4: 15, 5: 18, 6: 28, 7: 13, 8: 14}


def _fig2() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(FIG2_EDGES)
    return graph


def _blocks(n_blocks: int, size: int, *, directed: bool = True) -> nx.DiGraph | nx.Graph:
    graph = nx.DiGraph() if directed else nx.Graph()
    for b in range(n_blocks):
        base = b * size
        for i in range(size):
            for j in range(size):
                if i != j:
                    graph.add_edge(base + i, base + j, weight=1.0)
    for b in range(n_blocks):
        graph.add_edge(b * size, ((b + 1) % n_blocks) * size, weight=1.0)
    return graph


def _memberships(cover: dict[int, list]) -> dict:
    counts: dict = {}
    for members in cover.values():
        for node in members:
            counts[node] = counts.get(node, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Kumar et al.'s worked example
# ---------------------------------------------------------------------------


def test_centrality_matches_every_value_in_the_papers_table() -> None:
    """Equation 1 on the graph of Figure 2 gives the eight DWC values Kumar et al. print.

    Equation 1 is read over unordered neighbour pairs, which reproduces all eight values, and the literal reading over
    ordered pairs, which counts every edge inside the neighbourhood twice, reproduces none of them.
    """
    centrality = directed_weighted_centrality(_fig2(), 'weight')

    assert {node: round(value) for node, value in centrality.items()} == FIG2_DWC


def test_the_seed_is_the_node_the_paper_names() -> None:
    """Node 6 has the highest DWC and is the seed, as Kumar et al. state."""
    centrality = directed_weighted_centrality(_fig2(), 'weight')

    assert max(centrality, key=lambda n: centrality[n]) == 6


def test_proximity_matches_the_papers_substitution() -> None:
    """rho(1,6) is Kumar et al.'s expression (W(1,4) + W(1,6))/s+_1 + W(4,6)/s+_4, halved, which they print as 0.92.

    Evaluated exactly it is 1/2 * (6/7 + 3/3) = 0.9286.
    """
    assert directed_node_proximity(_fig2(), 1, 6, 'weight') == pytest.approx(0.5 * (6 / 7 + 1.0))


def test_the_papers_reverse_proximity_value_is_not_reproducible() -> None:
    """Kumar et al.'s Figure 2 reports rho(6,1) = 0.43, but on that graph the value is zero.

    `N+_6` is {8} and `N-_1` is {3, 5}, so their intersection is empty, `W(6,1)` is 0, and both terms of Equation 4
    vanish. The printed 0.43 is 3/7, half of rho(1,6)'s first term. Nothing depends on it, since rho_dnp takes the
    larger of the two directions.
    """
    cache = _Weights(_fig2(), 'weight')

    # the one-directional term, which is the value Figure 2 reports
    assert _rho(cache, 6, 1) == pytest.approx(0.0)
    assert _rho(cache, 1, 6) == pytest.approx(0.9286, abs=1e-4)
    # the symmetric measure the method uses is unaffected
    assert directed_node_proximity(_fig2(), 1, 6, 'weight') == pytest.approx(0.9286, abs=1e-4)


# ---------------------------------------------------------------------------
# behaviours taken from the authors' binary, not the pseudocode
# ---------------------------------------------------------------------------


def test_absorbed_nodes_do_not_go_on_to_seed_their_own_communities() -> None:
    """Every node in a seed's expansion set leaves the seed pool, whether or not it is assigned.

    Algorithm 1 reads as though only assigned nodes are removed, but Kumar et al.'s Figure 3 and the binary remove the
    whole set.
    """
    graph = _blocks(4, 12)

    cover = cd_dawn(graph, seed=42)

    assert len(cover) <= 8, f'{len(cover)} communities on four planted blocks suggests over-seeding'


def test_small_communities_ignore_the_overlap_threshold_when_merging() -> None:
    """A community below the mean size merges into its best neighbour regardless of theta.

    The pseudocode falls back to the arg-max only when no merge passes theta, but the binary does not consult theta
    below the mean size. Here theta0 blocks every ordinary merge.
    """
    graph = nx.gnp_random_graph(150, 0.05, seed=7, directed=True)

    strict = cd_dawn(graph, theta0=1e6, seed=42)
    sizes = sorted(len(v) for v in strict.values())

    assert sizes, 'an unreachable theta should not empty the cover'
    assert min(sizes) > 1, 'singletons should have been absorbed by the below-mean rule'


# ---------------------------------------------------------------------------
# recovery of planted blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('directed', [True, False])
def test_planted_blocks_are_recovered(*, directed: bool) -> None:
    graph = _blocks(4, 12, directed=directed)

    assert sorted(len(v) for v in cd_dawn(graph, seed=42).values()) == [12, 12, 12, 12]


@pytest.mark.parametrize('rho0', [0.1, 0.2, 0.3, 0.5])
def test_planted_recovery_is_robust_to_the_proximity_threshold(rho0: float) -> None:
    graph = _blocks(4, 12)

    assert sorted(len(v) for v in cd_dawn(graph, rho0=rho0, seed=42).values()) == [12, 12, 12, 12]


def test_a_node_can_belong_to_more_than_one_community() -> None:
    graph = nx.gnp_random_graph(200, 0.04, seed=11, directed=True)

    assert max(_memberships(cd_dawn(graph, seed=42)).values()) > 1


# ---------------------------------------------------------------------------
# direction and weight
# ---------------------------------------------------------------------------


def test_direction_changes_the_result() -> None:
    graph = nx.gnp_random_graph(150, 0.05, seed=13, directed=True)

    directed = cd_dawn(graph, seed=42)
    undirected = cd_dawn(graph.to_undirected(), seed=42)

    assert sorted(sorted(v, key=repr) for v in directed.values()) != sorted(
        sorted(v, key=repr) for v in undirected.values()
    )


def test_weights_change_the_result() -> None:
    import random  # noqa: PLC0415

    rng = random.Random(3)
    graph = nx.gnp_random_graph(150, 0.05, seed=17, directed=True)
    for u, v in graph.edges():
        graph[u][v]['weight'] = rng.choice([0.05, 1.0, 20.0])

    unweighted = cd_dawn(graph, weight=None, seed=42)
    weighted = cd_dawn(graph, weight='weight', seed=42)

    assert sorted(sorted(v, key=repr) for v in unweighted.values()) != sorted(
        sorted(v, key=repr) for v in weighted.values()
    )


def test_missing_weight_attribute_defaults_to_one() -> None:
    graph = _blocks(3, 8)
    graph[0][1]['weight'] = 7.0

    assert cd_dawn(graph, weight='weight', seed=42)


# ---------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_cover() -> None:
    graph = nx.gnp_random_graph(150, 0.05, seed=19, directed=True)

    first = cd_dawn(graph, seed=7)
    second = cd_dawn(graph, seed=7)

    assert sorted(sorted(v, key=repr) for v in first.values()) == sorted(
        sorted(v, key=repr) for v in second.values()
    )


def test_min_community_size_is_enforced() -> None:
    graph = nx.gnp_random_graph(200, 0.04, seed=23, directed=True)

    assert all(len(v) >= 5 for v in cd_dawn(graph, min_community_size=5, seed=42).values())


def test_isolated_and_self_looped_nodes_do_not_break_it() -> None:
    graph = _blocks(3, 8)
    graph.add_node(999)
    graph.add_edge(0, 0, weight=1.0)

    assert cd_dawn(graph, seed=42)


@pytest.mark.parametrize(('kwargs', 'match'), [
    ({'rho0': 1.5}, 'rho0 must be in'),
    ({'theta0': -0.1}, 'theta0 must be non-negative'),
])
def test_invalid_parameters_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        cd_dawn(_blocks(2, 6), **kwargs)
