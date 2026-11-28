"""Tests for the reference-free diagnostics on planted graphs, where accuracy is known."""

from __future__ import annotations

import inspect

from coverchecks.methods import oslom
from coverchecks.report import sources


def _total() -> sources.PlantedBatteryRow:
    return sources.planted_battery_rows()[-1]


def test_the_planted_setting_is_the_one_enron_ran_at() -> None:
    """The planted comparison runs OSLOM at the setting of the Enron comparison."""
    for row in sources.run('c3_enron.json'):
        if row['method'] == 'oslom':
            assert row['threshold'] == sources.ENRON_SETTING['threshold']
            assert row['oslom_runs'] == sources.ENRON_SETTING['runs'] == sources.ENRON_SETTING['higher_runs']
    assert inspect.signature(oslom.oslom).parameters['coverage'].default == sources.ENRON_SETTING['coverage']


def test_the_unweighted_configuration_is_the_more_accurate_on_most_realisations() -> None:
    total = _total()
    assert total.graphs == 160
    assert total.unweighted_better > 3 * total.weighted_better


def test_the_quality_measures_preferences_do_not_follow_accuracy_and_stabilitys_do() -> None:
    """The quality measures' preferences do not follow accuracy, but stability's do (criteria paper, Section 7.2)."""
    total = _total()
    for index in ('q_ov', 'q_dwo_w'):
        against = total.against[index] / total.unweighted_better
        with_accuracy = total.with_accuracy[index] / total.weighted_better
        assert against > 0.5, index
        assert abs(with_accuracy - against) < 0.15, index
    for index in ('omega', 'onmi'):
        against = total.against[index] / total.unweighted_better
        with_accuracy = total.with_accuracy[index] / total.weighted_better
        assert against < 0.5, index
        assert with_accuracy - against > 0.2, index


def test_the_shares_hold_at_both_depths_and_every_setting() -> None:
    """Stability's shares stay below half and the quality measures' above 60 percent (criteria paper, Section 7.2)."""
    shares = sources.planted_battery_shares()
    assert all(shares[index][1] < 50 for index in ('omega', 'onmi'))
    assert all(shares[index][0] > 60 for index in ('q_ov', 'q_dwo_w'))


def test_a_stability_gap_as_large_as_enrons_almost_always_points_to_the_more_accurate_arm() -> None:
    gap = sources.weight_view('Enron (internal)', 'oslom', 'real').versus_unweighted['omega'][0]  # ty: ignore[not-subscriptable]
    right, total = sources.stability_calibration('omega', gap)
    assert total > 100
    assert right / total > 0.95


def test_coarseness_is_not_the_condition_for_stabilitys_preference() -> None:
    """Q_ov prefers a coarser, less overlapping, and less accurate weighted configuration, and stability does not.

    This is the coarseness finding of the criteria paper's Section 8.1.
    """
    worse = [pair for pair in sources.planted_battery() if pair.unweighted_more_accurate]
    coarse = [pair for pair in worse if pair.weighted_coarser_and_less_overlapping]
    assert len(coarse) > len(worse) / 2
    assert sum(pair.prefers_weighted('q_ov') for pair in coarse) > 0.8 * len(coarse)
    assert sum(pair.prefers_weighted('omega') for pair in coarse) < 0.4 * len(coarse)


def test_on_enron_the_stability_gain_comes_with_the_weights_not_the_suppression() -> None:
    """Constant weights suppress overlap without a stability gain, and every permutation loses stability.

    The configurations are OSLOM's on the internal Enron graph (criteria paper, Section 5.3).
    """
    unweighted = sources.weight_view('Enron (internal)', 'oslom', 'real', arm='unweighted')
    real = sources.weight_view('Enron (internal)', 'oslom', 'real')
    constant = sources.weight_view('Enron (internal)', 'oslom', 'constant')
    assert real.versus_unweighted is not None
    assert real.versus_unweighted['omega'][1] > 0
    assert constant.overlap_pct < unweighted.overlap_pct / 1.5
    assert constant.versus_unweighted is not None
    _, low, high = constant.versus_unweighted['omega']
    assert low <= 0 <= high
    for view in sources.PERMUTATION_VIEWS:
        assert sources.weight_view('Enron (internal)', 'oslom', view).versus_unweighted['omega'][0] < 0, view  # ty: ignore[not-subscriptable]


def test_at_the_default_depth_every_control_is_resolved_below_the_unweighted_arm() -> None:
    """At depth 10/50, constant and permuted weights make OSLOM resolvably less stable (criteria paper, Section 5.3)."""
    assert sources.weight_view('Enron (internal)', 'oslom', 'real', '10/50').versus_unweighted['omega'][1] > 0  # ty: ignore[not-subscriptable]
    for view in ('constant', *sources.PERMUTATION_VIEWS):
        assert sources.weight_view('Enron (internal)', 'oslom', view, '10/50').versus_unweighted['omega'][2] < 0, view  # ty: ignore[not-subscriptable]
