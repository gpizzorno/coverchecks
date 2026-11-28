"""cdlib's implementation of Nicosia et al.'s Q_ov, checked against the definition.

Nicosia et al.'s condition (i) is that a cover placing every node in one community scores zero. The cdlib
implementation returns a positive constant there, and prefers that cover to the planted partition of every LFR
partition graph (criteria paper, Section 3.2).
"""

from __future__ import annotations

import pytest

from coverchecks.report import sources

pytestmark = pytest.mark.skipif(not (sources.RUNS / sources.PUBLIC_Q_OV).exists(),
                                reason='runs/public_q_ov.json has not been produced')


def test_the_checked_version_is_the_pinned_one() -> None:
    assert sources.public_q_ov().cdlib_version == '0.4.1'


def test_cdlib_violates_condition_i_on_every_structureless_graph() -> None:
    """The single community scores 0.1447 on all twenty graphs, whatever their size or density."""
    check = sources.public_q_ov()
    assert check.structureless_graphs == 20
    assert f'{check.structureless_low:.4f}' == f'{check.structureless_high:.4f}' == '0.1447'
    assert check.coverchecks_structureless < 1e-12


def test_cdlib_prefers_the_single_community_to_every_planted_partition() -> None:
    check = sources.public_q_ov()
    assert check.lfr_single_above_planted == check.lfr_graphs == 9
    assert check.lfr_single_low > check.lfr_planted_high
    assert check.karate_single > check.karate_louvain


def test_cdlibs_other_overlapping_modularity_is_lazars_as_defined() -> None:
    """`modularity_overlap` agrees with Lázár et al.'s Eq. 5, written independently, on every cover."""
    check = sources.public_q_ov()
    assert check.lazar_covers == 33
    assert check.lazar_largest_difference < 1e-12


def test_networkx_and_igraph_score_partitions_only() -> None:
    check = sources.public_q_ov()
    assert check.networkx_refuses_cover
    assert check.igraph_partition_only


_latest = pytest.mark.skipif(not (sources.RUNS / sources.PUBLIC_Q_OV_LATEST).exists(),
                             reason='runs/public_q_ov_latest.json has not been produced (scripts/make_latest_env.sh)')


@_latest
def test_graph_tool_scores_a_cover_as_the_partition_by_shared_memberships() -> None:
    """The graph-tool package accepts a cover and scores it as the partition by shared memberships."""
    check = sources.public_q_ov(sources.PUBLIC_Q_OV_LATEST)
    assert dict(check.versions)['graph-tool'] == '3.9'
    assert check.graph_tool_covers == 33
    assert check.graph_tool_overlapping == 32
    assert check.graph_tool_largest_difference < 1e-12


@_latest
def test_every_finding_is_identical_at_the_latest_releases() -> None:
    pinned, latest = sources.public_q_ov(), sources.public_q_ov(sources.PUBLIC_Q_OV_LATEST)
    assert dict(latest.versions)['networkx'] != dict(pinned.versions)['networkx'], 'a later release was checked'
    for name in ('structureless_low', 'structureless_high', 'lfr_single_above_planted', 'lazar_covers',
                 'lazar_largest_difference', 'networkx_refuses_cover', 'igraph_partition_only'):
        assert getattr(latest, name) == getattr(pinned, name), name
