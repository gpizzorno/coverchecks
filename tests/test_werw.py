"""Tests for WERW-Kpath (De Meo et al. 2013).

With no reference implementation to check against, the tests rest on exact combinatorial identities. Two of them pin
the kappa bound and the simple-path rule of Algorithm 1:

* With `kappa=1` every walk traverses exactly one edge, so the total weight added is exactly rho.
* On a triangle every walk traverses exactly three edges, because a simple path may not reuse an edge and after
  three steps every incident edge has been used.

De Meo et al.'s text and pseudocode disagree on how start vertices are drawn, and
`test_source_selection_prose_and_pseudocode_disagree` checks both readings.
"""

from __future__ import annotations

import networkx as nx
import pytest

from coverchecks.werw import _BASE_WEIGHT, WerwError, weighted_by_werw, werw_kpath


def _triangle() -> nx.Graph:
    return nx.Graph([(0, 1), (1, 2), (2, 0)])


def _barbell() -> nx.Graph:
    """Build two 5-cliques joined by a single bridge."""
    graph = nx.Graph()
    for base in (0, 10):
        for i in range(base, base + 5):
            for j in range(i + 1, base + 5):
                graph.add_edge(i, j)
    graph.add_edge(4, 10)
    return graph


def _total_added(centrality: dict, rho: int, n_edges: int) -> float:
    """Return the total weight the walks added, undoing the omega/rho normalization."""
    return sum(centrality.values()) * rho - n_edges * _BASE_WEIGHT


# ---------------------------------------------------------------------------
# exact identities for the kappa bound and the simple-path rule
# ---------------------------------------------------------------------------


def test_kappa_of_one_adds_exactly_one_unit_per_walk() -> None:
    """With kappa=1 each walk takes exactly one step, so rho units of weight are added in total.

    Every vertex of a triangle has an available edge, so no walk ends early, and the identity pins the length
    counter `N` of Algorithm 1.
    """
    rho = 500

    centrality = werw_kpath(_triangle(), kappa=1, walks=rho, rescale=False, seed=1)

    assert _total_added(centrality, rho, n_edges=3) == pytest.approx(rho)


def test_a_walk_cannot_reuse_an_edge() -> None:
    """On a triangle a simple path uses all three edges and then stops, whatever kappa is.

    After three steps the walk is back where it started with every incident edge marked, so
    Eq. 6's second condition halts it. If edges could be reused, a kappa=10 walk would add 10.
    """
    rho = 300

    centrality = werw_kpath(_triangle(), kappa=10, walks=rho, rescale=False, seed=2)

    assert _total_added(centrality, rho, n_edges=3) == pytest.approx(3 * rho)


@pytest.mark.parametrize('kappa', [1, 2, 3, 5])
def test_a_walk_never_exceeds_kappa_edges(kappa: int) -> None:
    """The total added can never beat rho*kappa, whatever the graph allows."""
    rho = 200
    graph = nx.complete_graph(6)

    centrality = werw_kpath(graph, kappa=kappa, walks=rho, rescale=False, seed=3)

    assert _total_added(centrality, rho, graph.number_of_edges()) <= rho * kappa + 1e-6


# ---------------------------------------------------------------------------
# properties of the measure
# ---------------------------------------------------------------------------


def test_the_reinforced_measure_is_far_more_dispersed_than_the_unreinforced_one() -> None:
    """Eq. 4's omega feedback, not the graph, generates most of the spread.

    At kappa=1 an unreinforced walk is uniform over edges, since it picks (u,v) with probability
    deg(u)/2m * 1/deg(u) + deg(v)/2m * 1/deg(v) = 1/m, so any dispersion at kappa=1 comes from the reinforcement.
    """
    import statistics  # noqa: PLC0415

    graph = nx.barabasi_albert_graph(120, 3, seed=4)

    def relative_sd(*, reinforce: bool) -> float:
        values = list(werw_kpath(graph, kappa=1, walks=20000,
                                 reinforce=reinforce, seed=4).values())
        return statistics.pstdev(values) / statistics.fmean(values)

    assert relative_sd(reinforce=False) < 0.25, 'unreinforced kappa=1 should be near-uniform'
    assert relative_sd(reinforce=True) > 2 * relative_sd(reinforce=False)


def test_the_definition_and_the_algorithm_are_different_measures() -> None:
    """Definition 3 says "random simple kappa-paths", but Eq. 4 selects in proportion to omega.

    `reinforce=False` is the literal definition and `reinforce=True` is Algorithm 1.
    """
    graph = _barbell()

    assert werw_kpath(graph, walks=800, reinforce=True, seed=4) != werw_kpath(
        graph, walks=800, reinforce=False, seed=4,
    )


def test_every_edge_keeps_a_positive_weight() -> None:
    """Omega starts at 1 (Algorithm 2 line 1), so an untraversed edge is still positive, not zero.

    A zero weight would remove the edge from OSLOM's weighted model.
    """
    graph = nx.path_graph(30)

    centrality = werw_kpath(graph, walks=10, seed=5)

    assert len(centrality) == graph.number_of_edges()
    assert all(value > 0 for value in centrality.values())


def test_rescaling_gives_mean_one_and_preserves_ratios() -> None:
    graph = _barbell()

    raw = werw_kpath(graph, walks=2000, rescale=False, seed=6)
    scaled = werw_kpath(graph, walks=2000, rescale=True, seed=6)

    assert sum(scaled.values()) / len(scaled) == pytest.approx(1.0)
    edges = list(raw)
    assert scaled[edges[0]] / scaled[edges[1]] == pytest.approx(raw[edges[0]] / raw[edges[1]])


# ---------------------------------------------------------------------------
# the two decisions De Meo et al. leave open
# ---------------------------------------------------------------------------


def test_source_selection_prose_and_pseudocode_disagree() -> None:
    """De Meo et al.'s Section 4.2 draws start vertices in proportion to degree, but Algorithm 2 line 4 uniformly.

    The text argues for degree-proportional selection and defines delta(v) for it, so `source='degree'` is the
    default, and `source='uniform'` is the literal pseudocode.
    """
    graph = nx.star_graph(20)  # maximally degree-skewed, so the choice has to show

    by_degree = werw_kpath(graph, walks=1500, source='degree', seed=7)
    uniform = werw_kpath(graph, walks=1500, source='uniform', seed=7)

    assert by_degree != uniform


def test_traversal_mode_changes_the_result_on_a_directed_graph() -> None:
    """'out' follows arcs, and 'both' walks the underlying undirected adjacency."""
    graph = nx.gnp_random_graph(80, 0.06, seed=8, directed=True)

    out_only = werw_kpath(graph, walks=1000, traversal='out', seed=9)
    either = werw_kpath(graph, walks=1000, traversal='both', seed=9)

    assert out_only != either


def test_traversal_mode_is_irrelevant_when_the_graph_is_undirected() -> None:
    graph = _barbell()

    assert werw_kpath(graph, walks=500, traversal='out', seed=10) == werw_kpath(
        graph, walks=500, traversal='both', seed=10,
    )


def test_out_traversal_still_weights_edges_when_walks_hit_sinks() -> None:
    """A directed acyclic chain ends every walk quickly, and the run still completes."""
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 4)])

    centrality = werw_kpath(graph, walks=200, traversal='out', seed=11)

    assert len(centrality) == 4
    assert all(value > 0 for value in centrality.values())


# ---------------------------------------------------------------------------
# an extension, seeding omega from existing weights
# ---------------------------------------------------------------------------


def test_initial_weight_seeds_omega_and_changes_the_outcome() -> None:
    """Existing edge weights, such as similarity scores, can seed omega in place of the uniform start."""
    graph = _barbell()
    for u, v in graph.edges():
        graph[u][v]['sim'] = 5.0 if {u, v} == {4, 10} else 0.5

    plain = werw_kpath(graph, walks=1000, seed=12)
    seeded = werw_kpath(graph, walks=1000, initial_weight='sim', seed=12)

    assert plain != seeded
    bridge = next(e for e in seeded if set(e) == {4, 10})
    assert seeded[bridge] > plain[bridge], 'a heavily pre-weighted bridge should gain, not lose'


def test_a_non_positive_initial_weight_is_refused_with_the_reason() -> None:
    graph = _triangle()
    nx.set_edge_attributes(graph, 1.0, 'sim')
    graph[0][1]['sim'] = 0.0

    with pytest.raises(WerwError, match='unreachable'):
        werw_kpath(graph, initial_weight='sim')


# ---------------------------------------------------------------------------
# contract
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_answer() -> None:
    graph = _barbell()

    assert werw_kpath(graph, walks=400, seed=13) == werw_kpath(graph, walks=400, seed=13)


def test_different_seeds_give_different_answers() -> None:
    graph = _barbell()

    assert werw_kpath(graph, walks=400, seed=13) != werw_kpath(graph, walks=400, seed=14)


def test_self_loops_are_never_traversed_but_still_reported() -> None:
    graph = _triangle()
    graph.add_edge(0, 0)

    centrality = werw_kpath(graph, walks=300, rescale=False, seed=15)

    assert (0, 0) in centrality
    assert centrality[(0, 0)] == pytest.approx(_BASE_WEIGHT / 300)


def test_a_graph_with_no_usable_edges_is_refused() -> None:
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    graph.add_edge(0, 0)

    with pytest.raises(WerwError, match='no edges'):
        werw_kpath(graph)


@pytest.mark.parametrize(('kwargs', 'match'), [
    ({'kappa': 0}, 'kappa must be at least 1'),
    ({'traversal': 'sideways'}, "traversal must be 'both' or 'out'"),
    ({'source': 'clever'}, "source must be 'degree' or 'uniform'"),
])
def test_invalid_parameters_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        werw_kpath(_triangle(), **kwargs)


def test_the_default_walk_count_follows_the_error_bound() -> None:
    """`rho = |V| log |V|` is the count Theorem 4.2 ties to an error of at most 1/|V|."""
    import math  # noqa: PLC0415

    graph = nx.complete_graph(50)
    expected = int(50 * math.log(50))

    centrality = werw_kpath(graph, kappa=1, rescale=False, seed=16)

    assert _total_added(centrality, expected, graph.number_of_edges()) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# handing the result to a method
# ---------------------------------------------------------------------------


def test_weighted_by_werw_annotates_a_copy_without_touching_the_original() -> None:
    graph = _barbell()

    weighted = weighted_by_werw(graph, walks=300, seed=17)

    assert all('werw' in d for _, _, d in weighted.edges(data=True))
    assert not any('werw' in d for _, _, d in graph.edges(data=True))


def test_weighted_by_werw_does_not_clobber_an_existing_weight_by_default() -> None:
    graph = _barbell()
    nx.set_edge_attributes(graph, 3.0, 'weight')

    weighted = weighted_by_werw(graph, walks=300, seed=18)

    assert all(d['weight'] == 3.0 for _, _, d in weighted.edges(data=True))
    assert all(d['werw'] != 3.0 for _, _, d in weighted.edges(data=True))


def test_the_output_is_usable_as_a_directed_weighted_input() -> None:
    """The output is the input OSLOM needs, a directed graph carrying a positive float on every edge."""
    graph = nx.gnp_random_graph(60, 0.08, seed=19, directed=True)

    weighted = weighted_by_werw(graph, attribute='weight', walks=500, seed=20)

    assert weighted.is_directed()
    assert weighted.number_of_edges() == graph.number_of_edges()
    assert all(float(d['weight']) > 0 for _, _, d in weighted.edges(data=True))
