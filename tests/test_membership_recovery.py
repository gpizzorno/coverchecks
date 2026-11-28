"""Tests for how much planted overlap OSLOM recovers as the membership cap rises (comparison paper, Section 5.5)."""

from __future__ import annotations

import pytest

from coverchecks.report import sources


def _recovery(suite: str, planted: int) -> sources.MembershipRecovery:
    """Return one row of the per-membership decomposition."""
    return next(r for r in sources.membership_recovery()
                if r.suite == suite and r.planted == planted)


def test_the_detector_recovers_less_overlap_when_more_is_planted() -> None:
    """Raising the planted membership cap lowers the share of the extra memberships recovered."""
    at_two, at_three = _recovery('om2', 2), _recovery('om3', 3)
    assert at_two.recovered is not None
    assert at_three.recovered is not None
    assert at_three.recovered < at_two.recovered
    assert at_three.recovered < at_two.recovered / 2, 'the fall should be large, not marginal'


def test_three_memberships_recover_the_second_at_two_fifths_the_rate() -> None:
    """At three planted memberships the second is recovered about two-fifths as often as at two.

    The rates are read at mu <= 0.5, where the decomposition counts recoveries rather than the memberships added at
    the floor.
    """
    at_two, at_three = _recovery('om2', 2), _recovery('om3', 3)
    assert at_two.recovered is not None
    assert at_three.recovered is not None
    # about two-fifths of the rate
    assert 0.37 < at_three.recovered / at_two.recovered < 0.43


def test_single_membership_nodes_are_unaffected_by_the_cap() -> None:
    """The loss is confined to the nodes carrying the extra memberships.

    The counts are read at mu <= 0.5, since at the floor the selected covers place single-membership nodes in more
    communities than overlapping ones.
    """
    ones = [_recovery(f'om{cap}', 1).held for cap in (2, 3, 4, 5)]
    many = [_recovery(f'om{cap}', cap).held for cap in (2, 3, 4, 5)]
    assert all(one == pytest.approx(1.0, abs=0.025) for one in ones), 'almost exactly one under every cap'
    # at mu <= 0.5 the single-membership count drifts by about 0.015 across the four caps, against a fall of 0.24 in
    # the overlapping nodes' count
    assert max(ones) - min(ones) < (many[0] - many[-1]) / 10, 'the decline is specific to the extra memberships'


def test_the_scoped_decomposition_reproduces_the_producers_summary_over_every_graph() -> None:
    """Over every graph, the per-graph rows weighted by their node counts give back the producer's own summary."""
    summary = sources.run('margin_decomposition.json')['summary']
    for row in sources.membership_recovery(scope='all'):
        entry = summary[row.suite][f'm{row.planted}']['OSLOM']
        assert row.held == pytest.approx(entry['memberships'], abs=1e-12), row
        assert row.agreement == pytest.approx(entry['agreement'], abs=1e-12), row
        assert row.nodes == entry['nodes'], row


def test_the_partitioner_holds_exactly_one_membership_everywhere() -> None:
    """The partition baseline, which the decomposition is read against, holds one membership per node."""
    for row in sources.membership_recovery():
        assert row.baseline_held == pytest.approx(1.0, abs=1e-9), row
