"""Tests for Q_dwo and Q_wo (Kumar et al. 2025, Eq. 12, and Kumar and Dohare 2019, Eq. 2)."""

from __future__ import annotations

import networkx as nx
import pytest

from coverchecks.benchmarks.ring import pairwise_merged, ring_of_cliques
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo, modularity_wo

# ---------------------------------------------------------------------------
# axioms
# ---------------------------------------------------------------------------


def test_a_single_community_containing_everything_scores_zero() -> None:
    """A cover that infers no structure scores zero, the first requirement of Nicosia et al.'s Section 3.1.

    Q_dwo satisfies it by construction, since with |K| = 1 and every node in exactly one community the overlap factor
    is 1 - |C|/(|C|.1) = 0.
    """
    graph = nx.karate_club_graph().to_directed()

    assert modularity_dwo(graph, {0: list(graph)}) == 0.0


def test_an_all_singleton_cover_scores_zero() -> None:
    """No community of the all-singleton cover has an internal edge, so its cohesion is zero."""
    graph = nx.karate_club_graph().to_directed()

    assert modularity_dwo(graph, {i: [n] for i, n in enumerate(graph)}) == 0.0


def test_an_empty_cover_scores_zero() -> None:
    assert modularity_dwo(nx.path_graph(5, create_using=nx.DiGraph), {}) == 0.0


def test_members_absent_from_the_graph_are_ignored() -> None:
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2)])
    cover = {0: [0, 1], 1: [2, 3]}
    polluted = {0: [0, 1, 'ghost'], 1: [2, 3, 'phantom']}

    assert modularity_dwo(graph, polluted) == pytest.approx(modularity_dwo(graph, cover))


# ---------------------------------------------------------------------------
# the formula
# ---------------------------------------------------------------------------


def test_two_isolated_reciprocal_dyads_score_the_maximum_cohesion() -> None:
    """Every unit of strength is internal, so lambda_C = 1 in both communities.

    With |K| = 2 and no overlap the penalty factor is 1 - 1/2, giving Q_dwo = 0.5. Q_dwo has no null model, so
    disconnected dense pieces maximize it.
    """
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2)])

    assert modularity_dwo(graph, {0: [0, 1], 1: [2, 3]}) == pytest.approx(0.5)


def test_lambda_is_the_mean_of_the_in_and_out_internal_fractions() -> None:
    """Hand-computed against Eq. 11 on an asymmetric graph, where in and out differ.

    Community {0, 1} with an internal edge 0->1 plus an outgoing 1->2 and an incoming 2->0::

        internal = W(0,1)            = 1
        s^-(C)   = in(0) + in(1)     = 1 + 1 = 2
        s^+(C)   = out(0) + out(1)   = 1 + 1 = 2
        lambda   = 0.5 * (1/2 + 1/2) * 1 = 0.5

    The other community {2} has no internal edge, so lambda = 0. |K| = 2, no overlap, so the
    penalty factor is 0.5 and Q_dwo = (0.5*0.5 + 0.5*0) / 2 = 0.125.
    """
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])

    assert modularity_dwo(graph, {0: [0, 1], 1: [2]}) == pytest.approx(0.125)


def test_q_dwo_reduces_to_q_wo_on_a_reciprocal_graph() -> None:
    """On a graph where every edge has an equal reciprocal, Q_dwo and Q_wo agree exactly.

    Q_dwo replaces Q_wo's `d_int(C)/d(C)` with `lambda_C`. When every edge has an equal
    reciprocal, `s^-(C) = s^+(C) = d(C)`, so `lambda_C = d_int(C)/d(C)`. A transposed in/out, a
    missing factor of two, or a wrong normalizer breaks the agreement.
    """
    undirected = nx.karate_club_graph()
    reciprocal = undirected.to_directed()
    cover = {0: list(range(17)), 1: list(range(17, 34))}

    assert modularity_dwo(reciprocal, cover) == pytest.approx(modularity_wo(undirected, cover))


def test_overlap_is_penalised() -> None:
    """The first factor lowers the score as memberships increase."""
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2), (1, 2), (2, 1)])
    disjoint = {0: [0, 1], 1: [2, 3]}
    overlapping = {0: [0, 1, 2], 1: [1, 2, 3]}

    assert modularity_dwo(graph, overlapping) < modularity_dwo(graph, disjoint)


def test_weights_are_read_when_asked_for_and_ignored_otherwise() -> None:
    """`weight=None` treats every edge as 1, even on a weighted graph."""
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=100.0)
    graph.add_edge(1, 0, weight=100.0)
    graph.add_edge(1, 2, weight=0.01)
    graph.add_edge(2, 1, weight=0.01)
    cover = {0: [0, 1], 1: [2]}

    weighted = modularity_dwo(graph, cover, weight='weight')
    unweighted = modularity_dwo(graph, cover)

    assert weighted > unweighted, 'the heavy internal edge should raise cohesion'


def test_a_partition_collapses_to_the_mean_cohesion_scaled_by_one_minus_one_over_k() -> None:
    """For a partition every node has |m_v| = 1, so the penalty factor is exactly 1 - 1/|K|.

    Q_dwo is a plain mean over communities, not a size-weighted sum, so a two-node community counts as much as one
    of 2,000 nodes.
    """
    graph = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)])
    cover = {0: [0, 1], 1: [2, 3], 2: [4, 5]}

    # three isolated reciprocal dyads: every lambda_C = 1, so Q_dwo = 1 - 1/3
    assert modularity_dwo(graph, cover) == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# resolution behaviour
# ---------------------------------------------------------------------------


def test_q_dwo_has_a_resolution_limit() -> None:
    """Q_dwo is not resolution-limit-free.

    On a ring of 4-cliques the reference cover wins at n = 10 and loses to the pairwise-merged cover at n = 16.
    """
    def truth_beats_merged(n_cliques: int) -> bool:
        graph, truth = ring_of_cliques(n_cliques)
        return modularity_dwo(graph, truth) > modularity_dwo(graph, pairwise_merged(truth))

    assert truth_beats_merged(10), 'expected Q_dwo to hold at n=10'
    assert not truth_beats_merged(16), (
        "Q_dwo no longer prefers the merged cover at n=16 -- the ring results of the criteria paper's §4.4 "
        'record that it does, so '
        'either the implementation changed or the finding needs revisiting'
    )
