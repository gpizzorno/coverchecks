"""Tests for Q_ds^ov through the validation ladders, read from the deposited run.

The structural ladder is deposited at 120 rungs because the measure's maximum sits as deep as k* + 37.
"""

from __future__ import annotations

import pytest

from coverchecks.report import sources


def test_the_oracle_passed_at_machine_precision() -> None:
    verdict = sources.qds_oracle()
    assert verdict['passed']
    assert verdict['checks'] == 7
    assert verdict['largest_difference'] < verdict['tolerance']


def test_below_the_boundary_it_is_q_ov_s_mirror() -> None:
    checks = sources.qds_checks('detectable')
    assert (checks.graphs, checks.merge, checks.split, checks.structural) == (40, 37, 40, 8)
    assert checks.noise == checks.graphs, 'the score never rises under randomized memberships'
    assert checks.beats_degenerate == 37
    assert checks.one_community_preferred == 3


def test_above_the_boundary_the_one_community_cover_wins() -> None:
    checks = sources.qds_checks('undetectable')
    assert (checks.graphs, checks.merge, checks.one_community_preferred) == (32, 5, 27)
    assert checks.split == checks.graphs, 'the random split never tempts it at any depth'


def test_the_structural_maximum_is_located_not_censored() -> None:
    checks = sources.qds_checks('all')
    assert len(checks.structural_offsets) == 56
    assert checks.structural_offsets[len(checks.structural_offsets) // 2] == 3
    assert max(checks.structural_offsets) == 37
    assert checks.worst_structural_margin == pytest.approx(0.0032, abs=5e-4)
    for row in sources.run(sources.QDS_LADDERS)['records']:
        rungs = row['split_structural']
        assert len(rungs) == 120, f"{row['stem']}: the deposited structural ladder is 120 rungs"
        best = max(rungs, key=lambda rung: rung['Q_ds_ov'])
        if best['Q_ds_ov'] > row['truth']['Q_ds_ov']:
            assert best['k'] != rungs[-1]['k'], f"{row['stem']}: a maximum at the last rung is not located"


def test_the_strata_partition_the_suites() -> None:
    assert sources.qds_checks('all').graphs == sources.qds_checks('detectable').graphs + \
        sources.qds_checks('undetectable').graphs
    with pytest.raises(ValueError, match='unknown stratum'):
        sources.qds_checks('everything')
