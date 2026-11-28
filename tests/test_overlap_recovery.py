"""Tests for detected against recovered planted overlap, and for the definitions of its precision and recall."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'eval_overlap_recovery', Path(__file__).parent.parent / 'scripts' / 'eval_overlap_recovery.py')
assert _SPEC is not None
assert _SPEC.loader is not None
recovery = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(recovery)


def _cells(reading: str) -> dict[tuple[str, float], dict]:
    return {(c.method, c.planted_overlap): c.values for c in sources.overlap_recovery('lfr-om2', reading)
            if c.stratum == 'detectable'}


def test_the_detected_overlap_figures_are_reproduced() -> None:
    with sources.first_realisation():
        best, mean = _cells('best'), _cells('mean')
    expected = {  # planted %: (mean over settings, best setting)
        'SLPA': {0.0: (25.7, 7.3), 10.0: (29.4, 13.1), 30.0: (35.7, 13.4), 50.0: (36.5, 16.6)},
        'OSLOM': {0.0: (0.0, 0.0), 10.0: (5.3, 5.6), 30.0: (11.9, 12.5), 50.0: (15.9, 16.9)},
    }
    for method, levels in expected.items():
        for planted, (over_settings, at_best) in levels.items():
            assert round(mean[method, planted]['detected_overlap_pct'], 1) == over_settings
            assert round(best[method, planted]['detected_overlap_pct'], 1) == at_best


def test_the_winners_overlap_is_nearly_always_right_and_mostly_missing() -> None:
    best = _cells('best')
    for planted in (10.0, 30.0, 50.0):
        # OSLOM's node precision is above 0.92 (comparison paper, Section 5.5)
        assert best['OSLOM', planted]['node_precision'] > 0.92
        assert best['OSLOM', planted]['node_recall'] < 0.55
    with sources.first_realisation():
        first = _cells('best')
    assert all(first['OSLOM', planted]['node_precision'] > 0.94 for planted in (10.0, 30.0, 50.0))


def test_a_method_can_detect_more_overlap_than_is_planted() -> None:
    """Ego-splitting detects more overlap than is planted, yet no method recovers all of the planted overlap."""
    best = _cells('best')
    assert best['ego-splitting', 10.0]['detected_overlap_pct'] > 10.0
    assert best['ego-splitting', 0.0]['detected_overlap_pct'] > 0
    for method in ('OSLOM', 'SLPA', 'ego-splitting'):
        for planted in (10.0, 30.0, 50.0):
            assert best[method, planted]['node_recall'] < 1


def test_a_partition_has_no_overlap_precision_and_zero_recall() -> None:
    best = _cells('best')
    assert best['Leiden', 30.0]['node_precision'] is None
    assert best['Leiden', 30.0]['node_recall'] == 0.0


def test_the_definitions_on_a_constructed_cover() -> None:
    truth = {0: [0, 1, 2, 3], 1: [3, 4, 5, 6]}        # node 3 planted in both
    cover = {0: [0, 1, 2, 3, 4], 1: [4, 5, 6]}         # node 4 detected in both, wrongly
    result = recovery.recovery(cover, truth, n_nodes=7)
    assert result['detected_overlap_pct'] == pytest.approx(100 / 7)
    assert result['node_precision'] == 0.0
    assert result['node_recall'] == 0.0
    # seven of eight detected memberships are right, node 4's in detected community 0 being the wrong one
    assert result['membership_precision'] == pytest.approx(7 / 8)
    # seven of eight planted memberships are recovered, node 3's in planted community 1 being the missing one
    assert result['membership_recall'] == pytest.approx(7 / 8)


def test_the_truth_recovers_itself_completely() -> None:
    truth = {0: [0, 1, 2], 1: [2, 3, 4]}
    result = recovery.recovery(truth, truth, n_nodes=5)
    assert result['node_precision'] == result['node_recall'] == 1.0
    assert result['membership_precision'] == result['membership_recall'] == 1.0


def test_nothing_planted_leaves_recall_undefined() -> None:
    result = recovery.recovery({0: [0, 1], 1: [1, 2]}, {0: [0, 1, 2]}, n_nodes=3)
    assert result['node_recall'] is None
    assert result['node_precision'] == 0.0
