"""Tests for the quality measures on the validation ladders and the granularity sweep, and the damping behind them.

The checks follow the criteria paper's Sections 4.1 to 4.3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from coverchecks.report import sources
from coverchecks.report.criteria.tables import criteria_tables


def _ladder_row(truth: float, merge: list[float], split: list[float], *, overlap: float = 0.0) -> dict:
    """Return one graph's record, shaped as `validate_quality_measures.py` writes it."""
    rung = lambda value, k: dict.fromkeys(sources.MEASURES, value) | {'k': k}  # noqa: E731
    return {
        'truth': dict.fromkeys(sources.MEASURES, truth),
        'merge': [rung(v, 10 - i) for i, v in enumerate(merge)],
        'split': [rung(v, 12 + i) for i, v in enumerate(split)],
        'true_k': 11,
        'overlap_pct': overlap,
    }


def test_a_measure_peaking_at_the_truth_is_counted(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'v.json').write_text(json.dumps([_ladder_row(1.0, [0.5], [0.5])]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert all(ladder.peaks == 1 for ladder in sources.ladders('v.json'))


def test_preferring_a_coarser_cover_is_a_failure(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'v.json').write_text(json.dumps([_ladder_row(0.5, [0.9], [0.1])]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    (first, *_) = sources.ladders('v.json')
    assert first.peaks == 0
    assert first.median_score_gap == pytest.approx(0.4)


def test_preferring_a_split_cover_is_also_a_failure(tmp_path: Path, monkeypatch) -> None:
    """A measure judged on the merge ladder alone would pass this row."""
    (tmp_path / 'v.json').write_text(json.dumps([_ladder_row(0.5, [0.1], [0.9])]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert all(ladder.peaks == 0 for ladder in sources.ladders('v.json'))


def test_the_partition_subset_excludes_overlapping_graphs(tmp_path: Path, monkeypatch) -> None:
    """DQ and LQ are undefined on overlapping covers, so they are read on the partition subset."""
    rows = [_ladder_row(1.0, [0.5], [0.5]), _ladder_row(1.0, [0.5], [0.5], overlap=30.0)]
    (tmp_path / 'v.json').write_text(json.dumps(rows))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.ladders('v.json')[0].graphs == 2
    assert sources.ladders('v.json', partitions_only=True)[0].graphs == 1


def test_the_reported_suite_matches_what_the_paper_claims() -> None:
    """On the nine partition graphs Q_ov never peaks at the planted cover (criteria paper, Section 4.2).

    `median_peak_k` is a located optimum, not the floor of the ladder, since a merge ladder stopped after eight rungs
    lies above Q_ov's maximum on every graph of this suite and gives 13. Run to `k = 1` it is 2.
    """
    ladders = {ladder.measure: ladder for ladder in sources.ladders('quality_validation.json', partitions_only=True)}

    assert ladders['Q_ov'].graphs == 9
    assert ladders['Q_ov'].peaks == 0
    assert ladders['Q_ov'].median_peak_k == 2
    assert ladders['Q_ov'].median_true_k == 21
    assert f"{ladders['Q_ov'].median_score_gap:.4f}" == '0.1197'


def test_q_ov_fails_at_every_granularity() -> None:
    """Q_ov peaks at the reference cover on no graph, while the damping varies by orders of magnitude.

    The null ratios use the product belonging form, the one Q_ov scores with. The bound on their span is set below
    the measured span, not at it.
    """
    low, high = sources.null_ratio_span()

    assert high / low > 5e3
    assert all(scores['Q_ov'].startswith('0/') for *_, scores in sources.granularity())


def test_the_granularity_sweep_carries_a_positive_control() -> None:
    """DQ's count changes across the sweep, so Q_ov's flat 0/21 is not the mark of an insensitive sweep."""
    rows = sources.granularity()
    coarsest, finest = rows[0][3], rows[-1][3]

    assert coarsest['DQ'] != finest['DQ']


def test_both_new_tables_are_latex_floats() -> None:
    for label in ('tab:peaks-at-truth', 'tab:granularity-dose'):
        body = cast('str', criteria_tables[label].emitter())
        assert f'\\label{{{label}}}' in body
        assert body.lstrip().startswith(('\\begin{table', '\\begin{wraptable}')), 'peaks-at-truth is wrapped'


def test_q_d_peaks_at_more_communities_than_q_ov_on_every_graph() -> None:
    """Q_ov and Q_d differ only in the damping."""
    rows = sources.damping()
    assert rows, 'the damping comparison has not been produced'
    assert all(row.peak_q_d > row.peak_q_ov for row in rows)


def test_the_damping_has_worn_off_by_the_time_q_ov_turns() -> None:
    """The damping is negligible at the reference cover and material at Q_ov's peak."""
    for row in sources.damping():
        assert row.ratio_at_truth < 0.01, row
        assert row.ratio_at_peak > 10 * row.ratio_at_truth, row


def test_the_damping_spans_three_orders_of_magnitude_on_both_sweeps() -> None:
    """The span holds per graph on each of the two reference covers, not only over the sweep as a whole."""
    for sweep in ('venues', 'partition'):
        ratios = [row['nulls']['null_ratio'] for row in sources.run(sources.GRANULARITY_SWEEPS[sweep])]
        assert max(ratios) / min(ratios) > 1000, sweep
        assert max(ratios) < 0.11, sweep  # the damping never exceeds 0.11
