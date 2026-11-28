"""Tests for the canonical SLPA propagation core.

The tests check four points of Xie, Szymanski, and Liu (2011): memory accumulates, the threshold is applied once
after propagation, a listener keeps the most popular label it hears, and the size constraints act after propagation.
"""

from __future__ import annotations

import random
from typing import Any

import networkx as nx
import pytest

from coverchecks.methods.slpa import slpa, slpa_to_comms_dict

NO_SIZE_LIMITS: dict[str, Any] = {'min_community_size': None, 'max_community_size': None, 'target_size_range': None}


def _memberships(cover: dict[int, list]) -> dict:
    """Return each node's number of memberships."""
    counts: dict = {}
    for members in cover.values():
        for node in members:
            counts[node] = counts.get(node, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# memory accumulates, and the threshold reads the accumulated distribution once
# ---------------------------------------------------------------------------


def test_threshold_reads_accumulated_frequencies_not_the_last_iteration() -> None:
    """On the arc A -> B, B's memory after three iterations is [B, A, A, A], and a threshold of 0.2 keeps both labels.

    A has no predecessor and keeps its memory [A]. B's own label has frequency 0.25, so a threshold of 0.3 keeps only
    A's, and a threshold applied at every iteration would remove B's own label the first time it fell below.
    """
    graph = nx.DiGraph([('A', 'B')])

    lenient = slpa(graph, max_iterations=3, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)
    assert _memberships(lenient)['B'] == 2, 'B should keep its own label at frequency 0.25 >= 0.2'

    strict = slpa(graph, max_iterations=3, threshold=0.3, random_seed=42, **NO_SIZE_LIMITS)
    assert _memberships(strict)['B'] == 1, 'B should drop its own label at frequency 0.25 < 0.3'


def test_longer_runs_dilute_the_initial_self_label() -> None:
    """The self-label's share falls as 1/(iterations + 1), from 0.25 at three iterations to 0.10 at nine.

    Only the first clears a threshold of 0.2. With a one-iteration memory, the run length could not change the outcome.
    """
    graph = nx.DiGraph([('A', 'B')])

    short = slpa(graph, max_iterations=3, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)
    long = slpa(graph, max_iterations=9, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)

    assert _memberships(short)['B'] == 2
    assert _memberships(long)['B'] == 1


def test_a_node_with_no_speakers_keeps_its_own_label() -> None:
    """Nothing is heard, so nothing is appended, and the node stays its own community."""
    graph = nx.DiGraph([('A', 'B')])
    graph.add_node('island')

    cover = slpa(graph, max_iterations=5, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)

    assert _memberships(cover)['island'] == 1


def test_every_node_is_covered_even_below_threshold() -> None:
    """A node whose labels all fall below the threshold keeps its most frequent one."""
    graph = nx.gnp_random_graph(60, 0.1, seed=7, directed=True)

    cover = slpa(graph, max_iterations=10, threshold=0.9, random_seed=42, **NO_SIZE_LIMITS)

    assert set(_memberships(cover)) == set(graph.nodes())


# ---------------------------------------------------------------------------
# the membership cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('threshold', [0.1, 0.2, 0.34, 0.5])
def test_memberships_never_exceed_one_over_threshold(threshold: float) -> None:
    """Label frequencies are normalized, so at most floor(1/threshold) labels can clear the threshold."""
    graph = nx.gnp_random_graph(80, 0.08, seed=11, directed=True)

    cover = slpa(graph, max_iterations=20, threshold=threshold, random_seed=42, **NO_SIZE_LIMITS)

    assert max(_memberships(cover).values()) <= int(1 / threshold)


# ---------------------------------------------------------------------------
# size constraints act after propagation
# ---------------------------------------------------------------------------


def test_size_constraints_are_skipped_when_all_three_are_none() -> None:
    """With all three `None`, the cover is the raw propagation's, which has communities of fewer than ten members."""
    graph = nx.gnp_random_graph(200, 0.05, seed=3, directed=True)

    raw = slpa(graph, max_iterations=20, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)
    constrained = slpa(
        graph,
        max_iterations=20,
        threshold=0.2,
        min_community_size=10,
        max_community_size=80,
        target_size_range=(20, 60),
        random_seed=42,
    )

    assert len(raw) > len(constrained)
    assert min(len(m) for m in raw.values()) < 10
    for members in constrained.values():
        assert 10 <= len(members) <= 80


def test_propagation_is_unaffected_by_the_size_arguments() -> None:
    """The cover before the size-shaping stage is the same under two very different size settings."""
    graph = nx.gnp_random_graph(150, 0.06, seed=5, directed=True)
    kwargs: dict[str, Any] = {'max_iterations': 15, 'threshold': 0.2, 'random_seed': 42}

    narrow: dict[str, float] = {}
    wide: dict[str, float] = {}
    slpa(graph, min_community_size=5, max_community_size=20, target_size_range=(8, 15), diagnostics=narrow, **kwargs)
    slpa(graph, min_community_size=40, max_community_size=900, target_size_range=(100, 400), diagnostics=wide, **kwargs)

    assert narrow['pre_filter_n_communities'] == wide['pre_filter_n_communities']
    assert narrow['pre_filter_overlap_pct'] == wide['pre_filter_overlap_pct']


# ---------------------------------------------------------------------------
# determinism and the random state
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_cover() -> None:
    graph = nx.gnp_random_graph(120, 0.06, seed=13, directed=True)
    kwargs: dict[str, Any] = {'max_iterations': 15, 'threshold': 0.2, **NO_SIZE_LIMITS}

    first = slpa(graph, random_seed=7, **kwargs)
    second = slpa(graph, random_seed=7, **kwargs)

    assert sorted(sorted(v) for v in first.values()) == sorted(sorted(v) for v in second.values())


def test_different_seeds_can_give_different_covers() -> None:
    graph = nx.gnp_random_graph(120, 0.06, seed=13, directed=True)
    kwargs: dict[str, Any] = {'max_iterations': 15, 'threshold': 0.2, **NO_SIZE_LIMITS}

    covers = {
        tuple(sorted(tuple(sorted(v)) for v in slpa(graph, random_seed=seed, **kwargs).values()))
        for seed in (1, 2, 3, 4, 5)
    }
    assert len(covers) > 1


def test_the_global_random_state_is_left_alone() -> None:
    """SLPA draws from a local `Random` instance and leaves the caller's random state untouched."""
    graph = nx.gnp_random_graph(60, 0.08, seed=17, directed=True)

    random.seed(999)
    before = random.random()
    random.seed(999)
    slpa(graph, max_iterations=10, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)
    after = random.random()

    assert before == after


# ---------------------------------------------------------------------------
# graph kinds and weighting
# ---------------------------------------------------------------------------


def test_undirected_graphs_propagate_over_all_neighbours() -> None:
    """On an undirected graph, a node's neighbours are its speakers."""
    graph = nx.karate_club_graph()

    cover = slpa(graph, max_iterations=15, threshold=0.2, random_seed=42, **NO_SIZE_LIMITS)

    assert set(_memberships(cover)) == set(graph.nodes())


def test_dlpa_weighting_changes_the_result_on_a_directed_graph() -> None:
    graph = nx.gnp_random_graph(120, 0.07, seed=19, directed=True)
    kwargs: dict[str, Any] = {'max_iterations': 15, 'threshold': 0.2, 'random_seed': 42, **NO_SIZE_LIMITS}

    plain = slpa(graph, use_dlpa_weights=False, **kwargs)
    weighted = slpa(graph, use_dlpa_weights=True, **kwargs)

    assert sorted(sorted(v) for v in plain.values()) != sorted(sorted(v) for v in weighted.values())


def test_edge_weights_are_honoured_when_present() -> None:
    """One speaker of weight 500 wins the listener's vote against five of weight 1."""
    graph = nx.DiGraph()
    for light in range(1, 6):
        graph.add_edge(f'light{light}', 'listener', weight=1.0)
        graph.add_node(f'light{light}')
    graph.add_edge('heavy', 'listener', weight=500.0)

    cover = slpa(graph, max_iterations=10, threshold=0.4, random_seed=42, **NO_SIZE_LIMITS)

    listener_comms = {cid for cid, members in cover.items() if 'listener' in members}
    heavy_comms = {cid for cid, members in cover.items() if 'heavy' in members}
    assert listener_comms & heavy_comms, 'the heavy speaker should dominate the listener'


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------


def test_diagnostics_report_the_cover_before_post_processing() -> None:
    """`pre_filter_*` describes the cover of the unconstrained run at the same seed.

    The size-shaping stage can leave the count unchanged while it alters memberships, so the count is compared for
    equality with the unconstrained run's, not with the result's.
    """
    graph = nx.gnp_random_graph(200, 0.05, seed=23, directed=True)
    kwargs: dict[str, Any] = {'max_iterations': 15, 'threshold': 0.2, 'random_seed': 42}
    diagnostics: dict[str, float] = {}

    slpa(
        graph,
        min_community_size=10,
        max_community_size=80,
        target_size_range=(20, 60),
        diagnostics=diagnostics,
        **kwargs,
    )
    unconstrained = slpa(graph, **kwargs, **NO_SIZE_LIMITS)

    assert diagnostics['pre_filter_n_communities'] == len(unconstrained)
    assert diagnostics['iterations_run'] == 15.0


def test_post_processing_loses_overlap_and_the_diagnostics_show_it() -> None:
    """The overlap before the size-shaping stage exceeds the detected cover's, by an amount the test does not fix."""
    graph = nx.gnp_random_graph(300, 0.04, seed=29, directed=True)
    diagnostics: dict[str, float] = {}

    cover = slpa(
        graph,
        max_iterations=15,
        threshold=0.15,
        min_community_size=10,
        max_community_size=120,
        target_size_range=(30, 90),
        diagnostics=diagnostics,
        random_seed=42,
    )

    counts = _memberships(cover)
    detected_overlap = 100 * sum(1 for c in counts.values() if c > 1) / len(counts)
    assert diagnostics['pre_filter_overlap_pct'] > detected_overlap


def _nested(cover: dict) -> int:
    sets = [set(members) for members in cover.values()]
    return sum(1 for i, a in enumerate(sets) if any(i != j and a < b for j, b in enumerate(sets)))


def test_nested_communities_are_kept_unlike_the_published_algorithm() -> None:
    """Nested communities are kept, a deviation from SLPA as published (comparison paper, Section A.2).

    Xie, Szymanski, and Liu (2011, p. 346) remove nested communities, so that the final communities are maximal, and
    this implementation has no such step.
    """
    graph = nx.karate_club_graph()
    cover = slpa(graph, max_iterations=100, threshold=0.1, min_community_size=None,
                 max_community_size=None, target_size_range=None, random_seed=1)
    assert _nested(cover) > 0


def test_the_conversion_step_keeps_a_community_nested_in_another() -> None:
    cover = slpa_to_comms_dict({'a': ['x', 'y'], 'b': ['x', 'y'], 'c': ['y']})
    assert sorted(sorted(m) for m in cover.values()) == [['a', 'b'], ['a', 'b', 'c']]
