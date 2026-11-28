"""Tests for connector-hub re-attachment (`coverchecks/hubs.py`).

OSLOM scores statistical surprise, not membership, so a node adjacent to a share of every community is placed in
none of them. The fixture graph has a provincial node wired only into block 0, which every null places there, and a
connector of the same degree wired evenly across all six blocks, which the two nulls place differently.
"""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pytest

from coverchecks.hubs import (
    _benjamini_hochberg,
    attachment_pvalues,
    connector_hubs,
    reattach,
)

BLOCKS = 6
BLOCK_SIZE = 40


def _blocked_graph() -> tuple[nx.Graph, dict[int, list[str]]]:
    """Build six sparse blocks, plus a provincial node and a uniform connector of equal degree.

    The two nulls diverge only on a sparse graph, where a hub's raw edge count is improbable under ER but
    unremarkable given its degree.
    """
    rng = random.Random(3)
    graph = nx.Graph()
    cover: dict[int, list[str]] = {}
    for block in range(BLOCKS):
        members = [f'b{block}_{i}' for i in range(BLOCK_SIZE)]
        cover[block] = members
        for index, source in enumerate(members):
            for target in members[index + 1:]:
                if rng.random() < 0.08:
                    graph.add_edge(source, target)

    for i in range(10):
        graph.add_edge('provincial', f'b0_{i}')
    for block in range(BLOCKS):
        for i in range(10):
            graph.add_edge('connector', f'b{block}_{i + 20}')
    return graph, cover


def _significant(pvalues: dict, alpha: float = 0.05) -> set:
    return {community for community, value in pvalues.items() if value < alpha}


# ---------------------------------------------------------------------------
# the two nulls
# ---------------------------------------------------------------------------


def test_a_provincial_node_is_significant_only_in_its_own_block() -> None:
    graph, cover = _blocked_graph()

    for null in ('degree', 'er'):
        assert _significant(attachment_pvalues(graph, cover, 'provincial', null=null)) == {0}, (
            f'provincial node misplaced under null={null}'
        )


def test_the_two_nulls_disagree_about_a_uniform_connector() -> None:
    """A connector spread evenly across the blocks is placed nowhere by the degree-corrected null and everywhere by ER.

    Its edge counts are what its degree predicts, but improbable under ER.
    """
    graph, cover = _blocked_graph()

    by_degree = _significant(attachment_pvalues(graph, cover, 'connector', null='degree'))
    by_er = _significant(attachment_pvalues(graph, cover, 'connector', null='er'))

    assert by_degree == set(), f'degree-corrected null placed the connector in {by_degree}'
    assert by_er == set(cover), f'ER null should place the connector everywhere, got {by_er}'


def test_the_connector_is_found_automatically() -> None:
    """`connector_hubs` finds the planted connector and no ordinary node."""
    graph, cover = _blocked_graph()

    assert connector_hubs(graph, cover) == ['connector']


# ---------------------------------------------------------------------------
# multiple testing
# ---------------------------------------------------------------------------


def test_benjamini_hochberg_accepts_everything_below_the_largest_passing_rank() -> None:
    """BH is a step-up procedure, so accepting at rank k accepts every smaller p-value too.

    The thresholds are 0.0125, 0.025, 0.0375, and 0.05, so 0.03 fails its own threshold but is accepted, since
    0.035 passes at the next rank.
    """
    pvalues = np.array([0.001, 0.03, 0.035, 0.9])

    keep = _benjamini_hochberg(pvalues, 0.05)

    assert keep.tolist() == [True, True, True, False]


def test_no_hypothesis_survives_when_every_p_value_is_large() -> None:
    assert not _benjamini_hochberg(np.array([0.4, 0.6, 0.99]), 0.05).any()


def test_correction_is_on_by_default_and_reduces_the_count() -> None:
    """Each node is tested against every community, so an uncorrected alpha of 0.05 admits about one in 20."""
    graph, cover = _blocked_graph()

    _, corrected = reattach(graph, cover, ['connector'], null='er', correct=True)
    _, raw = reattach(graph, cover, ['connector'], null='er', correct=False)
    _, default = reattach(graph, cover, ['connector'], null='er')

    assert corrected['corrected'] is True
    assert default['nodes']['connector']['added'] == corrected['nodes']['connector']['added']
    assert corrected['nodes']['connector']['added'] <= raw['nodes']['connector']['added']


# ---------------------------------------------------------------------------
# the cover contract
# ---------------------------------------------------------------------------


def test_reattach_does_not_mutate_the_input_cover() -> None:
    graph, cover = _blocked_graph()
    before = {cid: list(members) for cid, members in cover.items()}

    reattach(graph, cover, ['connector'], null='er')

    assert cover == before


def test_reattach_never_removes_an_existing_membership() -> None:
    graph, cover = _blocked_graph()
    cover[0] = [*cover[0], 'connector']

    new_cover, _ = reattach(graph, cover, ['connector'], null='degree')

    assert 'connector' in new_cover[0], 'an existing membership was dropped'
    for cid, members in cover.items():
        assert set(members) <= set(new_cover[cid])


def test_the_report_records_which_null_produced_the_cover() -> None:
    graph, cover = _blocked_graph()

    _, report = reattach(graph, cover, ['connector'], null='er', alpha=0.01)

    assert report['null'] == 'er'
    assert report['alpha'] == 0.01
    assert report['nodes']['connector']['tested'] == BLOCKS


def test_memberships_after_counts_existing_placements_too() -> None:
    """`added` excludes communities the node was already in, and `memberships_after` counts them."""
    graph, cover = _blocked_graph()
    cover[0] = [*cover[0], 'connector']

    _, report = reattach(graph, cover, ['connector'], null='er')
    info = report['nodes']['connector']

    assert info['already_placed'] == 1
    assert info['added'] == BLOCKS - 1
    assert info['memberships_after'] == BLOCKS


# ---------------------------------------------------------------------------
# robustness and guards
# ---------------------------------------------------------------------------


def test_a_cover_may_name_nodes_the_graph_does_not_have() -> None:
    graph, cover = _blocked_graph()
    cover[0] = [*cover[0], 'never_existed']

    pvalues = attachment_pvalues(graph, cover, 'provincial', null='degree')

    assert 0 in pvalues


def test_a_community_with_no_members_left_is_omitted() -> None:
    graph, cover = _blocked_graph()
    cover[99] = ['provincial']

    assert 99 not in attachment_pvalues(graph, cover, 'provincial', null='degree')


def test_an_unknown_null_is_rejected_by_name() -> None:
    graph, cover = _blocked_graph()

    with pytest.raises(ValueError, match='null must be one of'):
        attachment_pvalues(graph, cover, 'provincial', null='configuration')


def test_a_node_outside_the_graph_is_rejected() -> None:
    graph, cover = _blocked_graph()

    with pytest.raises(ValueError, match='not in the graph'):
        attachment_pvalues(graph, cover, 'nobody', null='degree')


def test_a_directed_graph_is_projected_rather_than_refused() -> None:
    """Membership is not a directed relation, so a directed graph is scored as its undirected projection."""
    graph, cover = _blocked_graph()
    directed = graph.to_directed()

    assert (attachment_pvalues(directed, cover, 'provincial', null='degree')
            == attachment_pvalues(graph, cover, 'provincial', null='degree'))


def test_one_definition_of_highest_degree_is_used_everywhere() -> None:
    """The hub-placement diagnostic and the hub-removal script rank hubs alike (criteria paper, Section 8.2)."""
    import inspect  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    from coverchecks import diagnostics  # noqa: PLC0415

    assert 'highest_degree(' in inspect.getsource(diagnostics.hub_placement)
    script = (Path(__file__).resolve().parents[1] / 'scripts' / 'eval_hub_conditioning.py').read_text()
    assert 'highest_degree(' in script
    assert 'sorted(undirected.degree()' not in script


def test_a_reciprocated_pair_counts_once() -> None:
    from coverchecks.hubs import distinct_degree, highest_degree  # noqa: PLC0415

    graph = nx.DiGraph()
    graph.add_edges_from([('mutual', 'a'), ('a', 'mutual'), ('mutual', 'b'), ('b', 'mutual')])  # two correspondents
    graph.add_edges_from([('broadcast', x) for x in 'cde'])                                   # three correspondents
    assert distinct_degree(graph, 'mutual') == 2
    assert graph.degree('mutual') == 4, 'in + out would rank it first'
    assert highest_degree(graph, 1) == ['broadcast']


def test_ties_are_broken_by_label_not_by_insertion_order() -> None:
    from coverchecks.hubs import highest_degree  # noqa: PLC0415

    first = nx.DiGraph([('z', 'x'), ('a', 'y')])
    second = nx.DiGraph([('a', 'y'), ('z', 'x')])
    assert highest_degree(first) == highest_degree(second)
