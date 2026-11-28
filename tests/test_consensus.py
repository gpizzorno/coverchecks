"""Tests for consensus clustering (`coverchecks/consensus.py`).

The procedure is that of Lancichinetti and Fortunato (2012, p. 6). The loop is driven by a stub method rather than
OSLOM, so that the expected outcome of convergence, thresholding, and orphan reconnection is exact.
"""

from __future__ import annotations

import random

import networkx as nx
import pytest

from coverchecks.consensus import (
    block_diagonality,
    coassociation,
    consensus_cover,
    consensus_graph,
)


def _is_weighted(graph: nx.Graph) -> bool:
    return any('weight' in data for _, _, data in graph.edges(data=True))


def _unstable_detector(truth: dict[int, list[str]], noise: int = 2):
    """Build a method that shuffles on an unweighted graph and settles on a weighted one.

    It stands in for OSLOM, whose disagreement across seeds comes from near-ties that the consensus matrix removes.
    """
    def detector(graph: nx.Graph, seed: int) -> dict[int, list[str]]:
        if _is_weighted(graph):
            return {cid: list(members) for cid, members in truth.items()}
        rng = random.Random(seed)
        cover = {cid: list(members) for cid, members in truth.items()}
        ids = sorted(cover)
        for _ in range(noise):
            source, target = rng.sample(ids, 2)
            if cover[source]:
                cover[target].append(cover[source].pop())
        return cover
    return detector


def _truth() -> dict[int, list[str]]:
    return {0: [f'a{i}' for i in range(8)], 1: [f'b{i}' for i in range(8)]}


# ---------------------------------------------------------------------------
# the consensus matrix
# ---------------------------------------------------------------------------


def test_a_pair_always_together_scores_one_and_never_together_is_absent() -> None:
    covers = [{0: ['x', 'y'], 1: ['z']}, {0: ['x', 'y'], 1: ['z']}]

    matrix = coassociation(covers)

    assert matrix[('x', 'y')] == 1.0
    assert ('x', 'z') not in matrix


def test_a_pair_together_in_half_the_runs_scores_one_half() -> None:
    covers = [{0: ['x', 'y']}, {0: ['x'], 1: ['y']}]

    assert coassociation(covers)[('x', 'y')] == 0.5


def test_a_pair_sharing_several_communities_still_counts_once_per_cover() -> None:
    """D is a frequency in [0, 1], so a pair in several communities of one cover counts once."""
    covers = [{0: ['x', 'y'], 1: ['x', 'y'], 2: ['x', 'y']}]

    assert coassociation(covers)[('x', 'y')] == 1.0


# ---------------------------------------------------------------------------
# the thresholded graph
# ---------------------------------------------------------------------------


def test_entries_below_the_threshold_are_dropped() -> None:
    """Both endpoints keep another edge, so the orphan rule does not put this one back."""
    matrix = {('x', 'y'): 0.9, ('z', 'w'): 0.8, ('y', 'z'): 0.2}

    graph = consensus_graph(matrix, ['x', 'y', 'z', 'w'], tau=0.5)

    assert graph.has_edge('x', 'y')
    assert graph.has_edge('z', 'w')
    assert not graph.has_edge('y', 'z'), 'a below-threshold pair survived'


def test_a_vertex_orphaned_by_the_threshold_is_reconnected_to_its_best_partner() -> None:
    """An orphaned node is reconnected to its highest entry (Lancichinetti and Fortunato 2012, p. 6)."""
    matrix = {('x', 'y'): 0.9, ('z', 'x'): 0.3, ('z', 'y'): 0.1}

    graph = consensus_graph(matrix, ['x', 'y', 'z'], tau=0.5)

    assert graph.degree('z') == 1, 'orphan was left disconnected'
    assert graph.has_edge('z', 'x'), 'orphan reconnected to the wrong partner'


def test_a_node_that_co_occurred_with_nothing_stays_isolated() -> None:
    graph = consensus_graph({('x', 'y'): 0.9}, ['x', 'y', 'lonely'], tau=0.5)

    assert graph.degree('lonely') == 0
    assert 'lonely' in graph


def test_every_node_appears_even_if_no_cover_placed_it() -> None:
    graph = consensus_graph({('x', 'y'): 0.9}, ['x', 'y', 'unplaced'], tau=0.5)

    assert set(graph.nodes()) == {'x', 'y', 'unplaced'}


# ---------------------------------------------------------------------------
# convergence measurement
# ---------------------------------------------------------------------------


def test_a_block_diagonal_matrix_scores_one() -> None:
    """Unanimous agreement, Lancichinetti and Fortunato's stop condition, scores one."""
    assert block_diagonality({('x', 'y'): 1.0, ('a', 'b'): 1.0}) == 1.0


def test_a_matrix_of_disagreement_scores_zero() -> None:
    assert block_diagonality({('x', 'y'): 0.5, ('a', 'b'): 0.3}) == 0.0


def test_block_diagonality_is_defined_for_an_empty_matrix() -> None:
    """A set of covers with no co-occurring pairs scores zero rather than dividing by zero."""
    assert block_diagonality({}) == 0.0


def test_the_report_tracks_progress_even_when_it_does_not_converge() -> None:
    """The report records block diagonality at every round, converged or not.

    Exact agreement is unreachable for large overlapping covers, so `converged: False` alone does not separate a loop
    making progress from a stalled one.
    """
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    def never_settles(_graph: nx.Graph, seed: int) -> dict[int, list[str]]:
        rng = random.Random(seed)
        members = [node for group in truth.values() for node in group]
        rng.shuffle(members)
        return {0: members[:8], 1: members[8:]}

    _, report = consensus_cover(graph, never_settles, n_runs=4, max_iterations=3)

    assert report['converged'] is False
    # one entry per round of covers scored, the last for the final covers
    assert len(report['block_diagonality_per_iteration']) == report['iterations'] + 1
    assert all(0.0 <= v <= 1.0 for v in report['block_diagonality_per_iteration'])
    # random shuffling makes no progress
    assert max(report['block_diagonality_per_iteration']) < 0.2


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------


def test_a_deterministic_detector_converges_without_doing_any_work() -> None:
    """When every run agrees, the consensus cover is that cover, after one round."""
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    cover, report = consensus_cover(
        graph, lambda _g, _s: {c: list(m) for c, m in truth.items()}, n_runs=3,
    )

    assert report['converged'] is True
    assert report['iterations'] == 1
    assert {frozenset(m) for m in cover.values()} == {frozenset(m) for m in truth.values()}


def test_an_unstable_detector_is_driven_to_agreement() -> None:
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    cover, report = consensus_cover(graph, _unstable_detector(truth), n_runs=5, tau=0.5)

    assert report['converged'] is True
    assert report['iterations'] > 1, 'the loop never actually iterated'
    assert report['distinct_covers_per_iteration'][0] > 1, 'first round should disagree'
    assert {frozenset(m) for m in cover.values()} == {frozenset(m) for m in truth.values()}


def test_failure_to_converge_is_reported_rather_than_hidden() -> None:
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    def never_settles(_graph: nx.Graph, seed: int) -> dict[int, list[str]]:
        rng = random.Random(seed)
        members = [node for group in truth.values() for node in group]
        rng.shuffle(members)
        return {0: members[:8], 1: members[8:]}

    _, report = consensus_cover(graph, never_settles, n_runs=4, max_iterations=3)

    assert report['converged'] is False
    assert report['iterations'] == 3


def test_seeds_are_not_reused_across_iterations() -> None:
    seen: list[int] = []
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    def recording(inner_graph: nx.Graph, seed: int) -> dict[int, list[str]]:
        seen.append(seed)
        return _unstable_detector(truth)(inner_graph, seed)

    consensus_cover(graph, recording, n_runs=4, max_iterations=3)

    assert len(seen) == len(set(seen)), f'a seed was reused: {seen}'


def test_precomputed_covers_are_used_for_the_first_iteration() -> None:
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)
    calls: list[int] = []

    def counting(_graph: nx.Graph, seed: int) -> dict[int, list[str]]:
        calls.append(seed)
        return {c: list(m) for c, m in truth.items()}

    cover, report = consensus_cover(
        graph, counting, n_runs=3,
        initial_covers=[{c: list(m) for c, m in truth.items()} for _ in range(3)],
    )

    assert calls == [], 'the detector was called despite initial_covers being supplied'
    assert report['converged'] is True
    assert len(cover) == len(truth)


def test_map_fn_is_used_for_every_detector_call() -> None:
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)
    batches: list[int] = []

    def counting_map(fn, graphs, seeds):
        pairs = list(zip(graphs, seeds, strict=True))
        batches.append(len(pairs))
        return [fn(g, s) for g, s in pairs]

    _, report = consensus_cover(
        graph, _unstable_detector(truth), n_runs=5, map_fn=counting_map,
    )

    assert batches, 'map_fn was never called'
    assert all(size == 5 for size in batches), f'wrong batch sizes: {batches}'
    assert report['converged'] is True


def test_the_default_map_fn_needs_no_pool() -> None:
    truth = _truth()
    graph = nx.Graph()
    for members in truth.values():
        nx.add_path(graph, members)

    _, report = consensus_cover(graph, _unstable_detector(truth), n_runs=4)

    assert report['converged'] is True


@pytest.mark.parametrize('tau', [0.0, 1.0])
def test_extreme_thresholds_do_not_crash(tau: float) -> None:
    matrix = {('x', 'y'): 0.5, ('y', 'z'): 1.0}

    graph = consensus_graph(matrix, ['x', 'y', 'z'], tau=tau)

    assert graph.number_of_nodes() == 3
