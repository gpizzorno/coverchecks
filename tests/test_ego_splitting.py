"""Tests for ego-splitting."""

from __future__ import annotations

import random

import networkx as nx
import pytest

from coverchecks.methods.ego_splitting import _ego_clusters, _persona_graph, ego_split, ego_split_stats


def _blocks(n_blocks: int, size: int, *, directed: bool = True) -> nx.DiGraph | nx.Graph:
    graph = nx.DiGraph() if directed else nx.Graph()
    for b in range(n_blocks):
        base = b * size
        for i in range(size):
            for j in range(size):
                if i != j:
                    graph.add_edge(base + i, base + j)
    for b in range(n_blocks):
        graph.add_edge(b * size, ((b + 1) % n_blocks) * size)
    return graph


def _memberships(cover: dict[int, list]) -> dict:
    counts: dict = {}
    for members in cover.values():
        for node in members:
            counts[node] = counts.get(node, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# the persona lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('local', ['components', 'leiden'])
@pytest.mark.parametrize('directed', [True, False])
def test_every_edge_maps_to_a_persona_pair(*, local: str, directed: bool) -> None:
    """The persona lookup is total, so no edge is silently dropped.

    Each endpoint of an edge is in the other's neighbourhood, and every neighbour falls in exactly one ego-net cluster.
    A missing persona would drop edges from the persona graph and shatter the cover into communities of about two.
    """
    graph = _blocks(4, 8, directed=directed)

    for source, target in graph.edges():
        if source == target:
            continue
        for node, neighbour in ((source, target), (target, source)):
            clusters = _ego_clusters(graph, node, local, None)
            hits = [i for i, cluster in enumerate(clusters) if neighbour in cluster]
            assert len(hits) == 1, f'{neighbour} appears in {len(hits)} personas of {node}'


# ---------------------------------------------------------------------------
# recovery of planted structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('directed', [True, False])
def test_planted_blocks_are_recovered(*, directed: bool) -> None:
    graph = _blocks(4, 12, directed=directed)

    cover = ego_split(graph, min_community_size=3, seed=42)

    assert sorted(len(v) for v in cover.values()) == [12, 12, 12, 12]


def test_a_bridging_node_lands_in_more_than_one_community() -> None:
    """A node whose ego-net falls into two pieces gets two personas.

    Two dense blocks of ten are built, and a further node is joined to five members of each.
    """
    graph = nx.Graph()
    for base in (0, 100):
        for i in range(base, base + 10):
            for j in range(base, base + 10):
                if i != j:
                    graph.add_edge(i, j)
    shared = 'shared'
    for i in list(range(5)) + list(range(100, 105)):
        graph.add_edge(shared, i)

    cover = ego_split(graph, min_community_size=3, seed=42)

    assert _memberships(cover)[shared] >= 2, 'the bridging node should be in both blocks'


def test_output_can_overlap_while_a_partition_cannot() -> None:
    graph = nx.karate_club_graph()

    cover = ego_split(graph, local='leiden', min_community_size=3, seed=42)

    assert max(_memberships(cover).values()) > 1


# ---------------------------------------------------------------------------
# direction and weight
# ---------------------------------------------------------------------------


def test_direction_is_carried_through_to_the_persona_graph() -> None:
    """A directed graph and its undirected projection give different covers."""
    graph = nx.gnp_random_graph(120, 0.06, seed=5, directed=True)

    directed = ego_split(graph, min_community_size=3, seed=42)
    undirected = ego_split(graph.to_undirected(), min_community_size=3, seed=42)

    assert sorted(sorted(v, key=repr) for v in directed.values()) != sorted(
        sorted(v, key=repr) for v in undirected.values()
    )


def test_weights_change_the_result() -> None:
    """Edge weights change the cover of a graph without clean structure.

    On planted or bridged blocks, the personas resolve the structure before the global clustering runs, so no
    weighting can change the cover.
    """
    rng = random.Random(3)
    graph = nx.gnp_random_graph(120, 0.08, seed=5, directed=True)
    for u, v in graph.edges():
        graph[u][v]['weight'] = rng.choice([0.05, 1.0, 20.0])

    unweighted = ego_split(graph, min_community_size=3, weight=None, seed=42)
    weighted = ego_split(graph, min_community_size=3, weight='weight', seed=42)

    assert sorted(sorted(v, key=repr) for v in unweighted.values()) != sorted(
        sorted(v, key=repr) for v in weighted.values()
    )


def test_missing_weight_attribute_defaults_to_one() -> None:
    """A graph with only some edges weighted does not raise."""
    graph = _blocks(3, 8, directed=False)
    first = next(iter(graph.edges()))
    graph[first[0]][first[1]]['weight'] = 5.0

    assert ego_split(graph, min_community_size=3, weight='weight', seed=42)


# ---------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------


def test_min_community_size_is_enforced() -> None:
    graph = nx.gnp_random_graph(200, 0.04, seed=11, directed=True)

    cover = ego_split(graph, min_community_size=8, seed=42)

    assert all(len(v) >= 8 for v in cover.values())


def test_same_seed_gives_the_same_cover() -> None:
    graph = nx.gnp_random_graph(150, 0.05, seed=13, directed=True)

    first = ego_split(graph, min_community_size=3, seed=7)
    second = ego_split(graph, min_community_size=3, seed=7)

    assert sorted(sorted(v, key=repr) for v in first.values()) == sorted(
        sorted(v, key=repr) for v in second.values()
    )


def test_isolated_and_self_looped_nodes_do_not_break_it() -> None:
    graph = _blocks(3, 8)
    graph.add_node('island')
    graph.add_edge(0, 0)

    assert ego_split(graph, min_community_size=3, seed=42)


def test_unknown_local_rule_is_rejected() -> None:
    with pytest.raises(ValueError, match='local must be'):
        ego_split(_blocks(2, 6), local='louvain')


# ---------------------------------------------------------------------------
# the blow-up diagnostic
# ---------------------------------------------------------------------------


def test_stats_flag_a_graph_whose_ego_nets_are_empty() -> None:
    """On a tree every ego-net is edgeless, so every neighbour becomes its own persona and ego-splitting degenerates."""
    tree = nx.balanced_tree(2, 6)

    stats = ego_split_stats(tree)

    assert stats['blowup_vs_degree'] > 0.9, 'a tree should sit near the degenerate limit'


def test_a_reciprocated_pair_counts_once_in_the_degree() -> None:
    """The ego-nets count distinct neighbours, so the fully reciprocated tree sits at the same limit."""
    tree = nx.balanced_tree(2, 6)

    directed = ego_split_stats(tree.to_directed())

    assert directed['mean_degree'] == pytest.approx(ego_split_stats(tree)['mean_degree'])
    assert directed['blowup_vs_degree'] > 0.9


def test_stats_are_benign_on_a_graph_with_real_local_structure() -> None:
    stats = ego_split_stats(_blocks(5, 15))

    assert stats['personas_per_node'] < 2.0
    assert stats['blowup_vs_degree'] < 0.3


# ---------------------------------------------------------------------------
# validation, as for CPMd, since no directed implementation exists to check the extension against
# the undirected method is checked against an independent rendering of Epasto et al.'s definition, and the directed
# extension on fully reciprocated graphs against the undirected method, where the two coincide
# ---------------------------------------------------------------------------


def _canonical_persona_edges(persona_graph: nx.Graph | nx.DiGraph, owner: dict[int, object]) -> set[frozenset]:
    """Return each persona edge as a pair of (node, the neighbours its persona covers)."""
    def persona(p: int) -> tuple:
        neighbours = set(persona_graph.successors(p)) | set(persona_graph.predecessors(p)) \
            if persona_graph.is_directed() else set(persona_graph.neighbors(p))  # ty: ignore[missing-attribute]
        return (owner[p], frozenset(owner[q] for q in neighbours))
    return {frozenset((persona(p), persona(q))) for p, q in persona_graph.edges()}


def _definition_persona_edges(graph: nx.Graph) -> set[frozenset]:
    """Build Epasto, Lattanzi, and Paes Leme's (2017) persona edges from the definition, independently of the module.

    Each node's ego-net (its neighbours, itself left out) is split into connected components, one persona per component,
    and each edge {u, v} joins u's persona holding v to v's persona holding u.
    """
    persona_of: dict[object, dict[object, frozenset]] = {}
    for u in graph.nodes():
        ego = graph.subgraph(set(graph.neighbors(u)) - {u})
        persona_of[u] = {}
        for component in nx.connected_components(ego):
            for v in component:
                persona_of[u][v] = frozenset(component)
    return {frozenset(((u, persona_of[u][v]), (v, persona_of[v][u]))) for u, v in graph.edges() if u != v}


@pytest.mark.parametrize('seed', range(12))
def test_the_persona_graph_is_the_published_definition(seed: int) -> None:
    graph = nx.gnp_random_graph(40, 0.12, seed=seed)
    persona_graph, owner = _persona_graph(graph, 'components', None)
    assert _canonical_persona_edges(persona_graph, owner) == _definition_persona_edges(graph)


@pytest.mark.parametrize('seed', range(12))
def test_on_reciprocated_arcs_the_directed_extension_is_the_undirected_method(seed: int) -> None:
    graph = nx.gnp_random_graph(40, 0.12, seed=seed)
    reciprocated = graph.to_directed()
    undirected_personas, owner_u = _persona_graph(graph, 'components', None)
    directed_personas, owner_d = _persona_graph(reciprocated, 'components', None)
    assert _canonical_persona_edges(directed_personas, owner_d) == _canonical_persona_edges(undirected_personas, owner_u)
    assert directed_personas.number_of_edges() == 2 * undirected_personas.number_of_edges(), 'each edge as both arcs'
    # directed modularity on a reciprocated graph is undirected modularity, so the covers are identical
    # (comparison paper, Appendix A.3)
    a = ego_split(graph, resolution=1.0, min_community_size=1, seed=7)
    b = ego_split(reciprocated, resolution=1.0, min_community_size=1, seed=7)
    canonical = lambda cover: sorted(sorted(members) for members in cover.values())  # noqa: E731
    assert canonical(a) == canonical(b)
