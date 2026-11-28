"""Tests of the operational definition of "coarse", and of its readings on the planted and real graphs.

A resolution measure is low at both degenerate extremes, the all-singleton cover and the single community.
"""

from __future__ import annotations

import pytest

from coverchecks.diagnostics import GIANT_SHARE, SIZE_FLOOR, resolution
from coverchecks.report import sources

N = 1000


def test_both_degenerate_extremes_resolve_nothing() -> None:
    singletons = resolution({i: [i] for i in range(N)}, N)
    giant = resolution({0: list(range(N))}, N)
    for measures in (singletons, giant):
        assert measures['resolved_fraction'] == 0.0
        assert measures['effective_resolution_per_kn'] == pytest.approx(1.0)


def test_equal_communities_count_as_themselves() -> None:
    twenty = resolution({i: list(range(i * 50, (i + 1) * 50)) for i in range(20)}, N)
    assert twenty['effective_resolution_per_kn'] == pytest.approx(20.0)
    assert twenty['resolved_fraction'] == 1.0
    assert twenty['substantive_per_kn'] == 20.0


def test_a_giant_community_is_not_resolution_but_is_still_counted_as_substantive() -> None:
    """The substantive count has no cap on community size, but the other two measures exclude a giant community."""
    cover = {0: list(range(int(GIANT_SHARE * N) + 1)), 1: list(range(int(GIANT_SHARE * N) + 1, N))}
    measures = resolution(cover, N)
    assert measures['substantive_per_kn'] == 2.0
    assert measures['resolved_fraction'] == pytest.approx(1 - (int(GIANT_SHARE * N) + 1) / N)


def test_debris_and_unplaced_nodes_pool_into_one_unresolved_class() -> None:
    half = {i: list(range(i * 50, (i + 1) * 50)) for i in range(10)}
    with_debris = resolution({**half, **{100 + j: [500 + j] for j in range(SIZE_FLOOR * 10)}}, N)
    unplaced = resolution(half, N)
    assert with_debris == unplaced


def test_the_chosen_measure_ranks_the_planted_settings_where_the_others_saturate() -> None:
    for suite in sources.STABILITY_SUITES:
        for method in ('OSLOM', 'SLPA'):
            chosen = sources.coarseness_summary(method, suite, 'detectable')
            fraction = sources.coarseness_summary(method, suite, 'detectable', 'resolved_fraction')
            assert chosen is not None
            assert fraction is not None
            assert chosen.graphs >= fraction.graphs, (suite, method)
    assert sources.COARSENESS_MEASURES[0] == 'effective_resolution_per_kn'


def test_q_ov_prefers_the_coarser_setting_for_label_propagation_everywhere() -> None:
    for suite in sources.STABILITY_SUITES:
        for stratum in ('detectable', 'beyond'):
            summary = sources.coarseness_summary('SLPA', suite, stratum)
            assert summary is not None
            # -0.89 to -0.95 on SLPA's grid continued to threshold 0.5 (`pext_`)
            # -0.886 on the block-model suite in the mixing range beyond detection
            assert summary.q_ov[0] < -0.85, (suite, stratum)


def test_the_significance_method_s_stability_does_not_prefer_coarser_settings() -> None:
    """On planted graphs OSLOM's stability does not favour the coarser setting, against the bias's stability half."""
    for suite in sources.STABILITY_SUITES:
        summary = sources.coarseness_summary('OSLOM', suite, 'detectable')
        assert summary is not None
        assert summary.stability[0] >= 0, suite


def test_on_real_data_q_ov_prefers_the_coarser_arm_and_stability_does_except_on_the_unrestricted_graph() -> None:
    """The verdicts compare OSLOM's two weight configurations on each real graph (criteria paper, Section 8.1).

    SLPA's stability differences all lie within their intervals (`sources.weight_view(...).versus_unweighted`), so
    its configurations give no direction.
    """
    verdicts = {v.corpus: v for v in sources.real_coarseness_verdicts() if v.method == 'OSLOM'}
    assert set(verdicts) == {'Advogato', 'Enron (internal)', 'Enron (full)'}
    assert all(v.q_ov_prefers_coarser for v in verdicts.values())
    assert verdicts['Enron (internal)'].stability_prefers_coarser
    assert verdicts['Advogato'].stability_prefers_coarser
    assert not verdicts['Enron (full)'].stability_prefers_coarser, 'the dissent section 8.1 already reports'


def test_the_real_arms_are_the_published_ones() -> None:
    shapes = {(c.corpus, c.method, c.arm): c for c in sources.cover_shapes()}
    for row in sources.real_coarseness():
        assert row.stability == shapes[row.corpus, row.method, row.arm].omega
