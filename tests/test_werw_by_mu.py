"""Tests for WERW pre-weighting by mixing range, and at mu = 0.6 on its own."""

from __future__ import annotations

import pytest

from coverchecks.report import sources


def test_the_all_graph_stratum_is_the_werw_tables() -> None:
    published = {arm.arm: arm for arm in sources.werw_arms()}
    for cell in (c for c in sources.werw_by_mu() if c.stratum == 'all'):
        arm = published[cell.arm]
        assert (cell.pairs, cell.wins, cell.losses) == (arm.pairs, arm.wins, arm.losses)
        assert cell.mean_delta == pytest.approx(arm.mean_delta, abs=1e-12)
        assert cell.median_delta == pytest.approx(arm.median_delta, abs=1e-12)


def test_the_hard_stratum_is_the_werw_tables_last_column() -> None:
    published = {arm.arm: arm.mean_delta_hard for arm in sources.werw_arms()}
    for cell in (c for c in sources.werw_by_mu() if c.stratum == 'mu >= 0.5'):
        assert cell.mean_delta == pytest.approx(published[cell.arm], abs=1e-12)


def test_every_arm_loses_every_pair_at_mu_six() -> None:
    """At mu = 0.6, where De Meo et al. reported their only significant gain, each configuration loses all 60 pairs."""
    six = [c for c in sources.werw_by_mu() if c.stratum == 'mu = 0.6']
    assert len(six) == 5
    for cell in six:
        assert (cell.pairs, cell.wins, cell.losses) == (60, 0, 60), cell.arm
        assert -0.24 < cell.mean_delta < -0.21
