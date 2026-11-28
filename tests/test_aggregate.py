"""Tests for the aggregation of results across wiki-topcats subsamples."""

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from coverchecks.cluster.aggregate import (
    aggregate_runs,
    compare_dlpa,
    confidence_interval,
    paired_dlpa_comparison,
)
from coverchecks.cluster.grid import Manifest
from coverchecks.cluster.runner import PARTS_DIR

GRID = {
    'threshold': [0.1, 0.3],
    'max_iterations': [20],
    'min_community_size': [5],
    'max_community_size': [200],
    'target_size_range': [[15, 100]],
    'use_dlpa_weights': [False, True],
}


def _write_run(root: Path, label: str, values: dict[tuple[float, bool], float]) -> Path:
    """Write a completed run directory with a known ov_modularity per combination."""
    run_dir = root / label
    combinations = []
    records = []
    for (threshold, dlpa), score in values.items():
        params = {
            'graph_label': label,
            'threshold': threshold,
            'max_iterations': 20,
            'min_community_size': 5,
            'max_community_size': 200,
            'target_size_range': (15, 100),
            'use_dlpa_weights': dlpa,
            'combination_id': f'{label}-{threshold}-{dlpa}',
        }
        combinations.append(params)
        records.append({**params, 'target_size_range': [15, 100], 'n_seeds': 5, 'ov_modularity_mean': score})

    Manifest(
        dataset=f'wikitopcats:{label}',
        graph_label=label,
        grid=GRID,
        combinations=combinations,
        n_seeds=5,
    ).save(run_dir)

    parts = run_dir / PARTS_DIR
    parts.mkdir(parents=True, exist_ok=True)
    with (parts / 'task-00001.jsonl').open('w') as handle:
        for record in records:
            handle.write(json.dumps(record) + '\n')
    return run_dir


@pytest.fixture
def three_runs(tmp_path: Path) -> list[Path]:
    """Return three subsamples on which the standard configuration beats DLPA at both thresholds."""
    return [
        _write_run(tmp_path, 'sub00', {(0.1, False): 0.30, (0.1, True): 0.20, (0.3, False): 0.40, (0.3, True): 0.25}),
        _write_run(tmp_path, 'sub01', {(0.1, False): 0.34, (0.1, True): 0.22, (0.3, False): 0.44, (0.3, True): 0.27}),
        _write_run(tmp_path, 'sub02', {(0.1, False): 0.32, (0.1, True): 0.24, (0.3, False): 0.42, (0.3, True): 0.29}),
    ]


# ---------------------------------------------------------------------------
# confidence_interval
# ---------------------------------------------------------------------------


def test_ci_of_identical_values_is_zero_width() -> None:
    mean, half_width, sem = confidence_interval([0.5, 0.5, 0.5])
    assert mean == pytest.approx(0.5)
    assert half_width == pytest.approx(0.0)
    assert sem == pytest.approx(0.0)


def test_ci_of_a_single_observation_is_nan_not_zero() -> None:
    """One subsample carries no spread, so its interval is undefined rather than of zero width."""
    mean, half_width, sem = confidence_interval([0.42])
    assert mean == pytest.approx(0.42)
    assert math.isnan(half_width)
    assert math.isnan(sem)


def test_ci_of_no_observations_is_all_nan() -> None:
    assert all(math.isnan(v) for v in confidence_interval([]))


def test_ci_uses_students_t_not_the_normal() -> None:
    """At n=3 the t critical value (4.303) is far above the normal's 1.96."""
    values = [0.30, 0.34, 0.32]
    _, half_width, sem = confidence_interval(values, confidence=0.95)
    assert half_width == pytest.approx(sem * 4.302652, rel=1e-4)


def test_ci_widens_with_spread() -> None:
    _, tight, _ = confidence_interval([0.50, 0.51, 0.49])
    _, wide, _ = confidence_interval([0.20, 0.80, 0.50])
    assert wide > tight


def test_ci_ignores_nan_entries() -> None:
    mean, _, _ = confidence_interval([0.4, float('nan'), 0.6])
    assert mean == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# aggregate_runs
# ---------------------------------------------------------------------------


def test_aggregate_groups_by_parameters_across_runs(three_runs: list[Path]) -> None:
    aggregated = aggregate_runs(three_runs)

    # two thresholds by two configurations, with and without DLPA weights, pooled over the three subsamples
    assert len(aggregated) == 4
    assert set(aggregated['n_subsamples']) == {3}
    assert set(aggregated['ov_modularity_mean_n']) == {3}


def test_aggregate_computes_the_expected_mean(three_runs: list[Path]) -> None:
    aggregated = aggregate_runs(three_runs)
    row = aggregated[(aggregated['threshold'] == 0.1) & (~aggregated['use_dlpa_weights'].astype(bool))].iloc[0]
    assert row['ov_modularity_mean_mean'] == pytest.approx((0.30 + 0.34 + 0.32) / 3)
    assert row['ov_modularity_mean_ci'] > 0


def test_aggregate_does_not_group_by_combination_id(three_runs: list[Path]) -> None:
    """`combination_id` depends on `graph_label`, so identical parameters have a different ID on each subsample."""
    aggregated = aggregate_runs(three_runs)
    assert 'combination_id' not in aggregated.columns
    assert len(aggregated) == 4, 'grouped by ID instead of parameters'


def test_aggregate_skips_empty_runs(three_runs: list[Path], tmp_path: Path) -> None:
    empty = _write_run(tmp_path, 'sub_empty', {})
    aggregated = aggregate_runs([*three_runs, empty])
    assert set(aggregated['n_subsamples']) == {3}


def test_aggregate_with_no_results_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='No results found'):
        aggregate_runs([_write_run(tmp_path, 'sub_empty', {})])


def test_aggregate_warns_about_missing_metrics(three_runs: list[Path], capsys) -> None:
    aggregate_runs(three_runs, metrics=['ov_modularity_mean', 'not_a_metric'])
    assert 'not_a_metric' in capsys.readouterr().out


# ---------------------------------------------------------------------------
# compare_dlpa
# ---------------------------------------------------------------------------


def test_compare_dlpa_pairs_the_two_arms(three_runs: list[Path]) -> None:
    comparison = compare_dlpa(aggregate_runs(three_runs))

    assert len(comparison) == 2, 'one row per parameter setting, not per arm'
    assert 'delta' in comparison.columns
    # the fixture makes DLPA worse everywhere
    assert (comparison['delta'] < 0).all()


def test_compare_dlpa_delta_is_dlpa_minus_standard(three_runs: list[Path]) -> None:
    comparison = compare_dlpa(aggregate_runs(three_runs))
    row = comparison[comparison['threshold'] == 0.1].iloc[0]
    expected = (0.20 + 0.22 + 0.24) / 3 - (0.30 + 0.34 + 0.32) / 3
    assert row['delta'] == pytest.approx(expected)


def test_compare_dlpa_requires_the_arm_to_have_been_swept() -> None:
    frame = pd.DataFrame([{'threshold': 0.1, 'ov_modularity_mean_mean': 0.3}])
    with pytest.raises(ValueError, match='use_dlpa_weights'):
        compare_dlpa(frame)


# ---------------------------------------------------------------------------
# paired_dlpa_comparison
# ---------------------------------------------------------------------------


def test_paired_comparison_cancels_the_between_subsample_effect(tmp_path: Path) -> None:
    """A small, consistent DLPA difference is detected despite a large between-subsample effect.

    The subsamples sit at modularities of 0.30, 0.60, and 0.90, and DLPA is 0.05 higher within each. A difference of
    aggregated means inherits the between-subsample spread, and pairing within a subsample removes it.
    """
    from coverchecks.cluster.aggregate import paired_dlpa_comparison  # noqa: PLC0415

    runs = [
        _write_run(tmp_path, f'sub{i}', {(0.1, False): base, (0.1, True): base + 0.05})
        for i, base in enumerate((0.30, 0.60, 0.90))
    ]

    paired = paired_dlpa_comparison(runs, metric='ov_modularity_mean')
    row = paired.iloc[0]

    assert row['delta_mean'] == pytest.approx(0.05)
    assert row['delta_ci'] == pytest.approx(0.0, abs=1e-9), 'delta is identical in every pair'
    assert row['n_pairs'] == 3

    # unpaired, each configuration's own interval spans the whole range
    unpaired = aggregate_runs(runs, metrics=['ov_modularity_mean'])
    assert unpaired['ov_modularity_mean_ci'].max() > 0.3


def test_paired_comparison_flags_significance(tmp_path: Path) -> None:
    from coverchecks.cluster.aggregate import paired_dlpa_comparison  # noqa: PLC0415

    consistent = [
        _write_run(tmp_path / 'a', f'sub{i}', {(0.1, False): 0.30, (0.1, True): 0.30 + d})
        for i, d in enumerate((0.09, 0.10, 0.11))
    ]
    noisy = [
        _write_run(tmp_path / 'b', f'sub{i}', {(0.1, False): 0.30, (0.1, True): 0.30 + d})
        for i, d in enumerate((-0.20, 0.02, 0.25))
    ]

    assert paired_dlpa_comparison(consistent).iloc[0]['significant']
    assert not paired_dlpa_comparison(noisy).iloc[0]['significant']


def test_paired_comparison_only_uses_settings_present_in_both_arms(tmp_path: Path) -> None:
    """A setting measured in only one configuration cannot be paired, and is dropped."""
    from coverchecks.cluster.aggregate import paired_dlpa_comparison  # noqa: PLC0415

    runs = [
        _write_run(tmp_path, 'sub00', {(0.1, False): 0.30, (0.1, True): 0.35, (0.3, False): 0.40}),
        _write_run(tmp_path, 'sub01', {(0.1, False): 0.32, (0.1, True): 0.37, (0.3, False): 0.42}),
    ]
    paired = paired_dlpa_comparison(runs)

    assert len(paired) == 1, 'threshold 0.3 has no DLPA arm and must not appear'
    assert paired.iloc[0]['threshold'] == 0.1


def test_paired_comparison_requires_the_arm(tmp_path: Path) -> None:
    from coverchecks.cluster.aggregate import paired_dlpa_comparison  # noqa: PLC0415

    run = _write_run(tmp_path, 'sub00', {(0.1, False): 0.3})
    frame = pd.read_json(run / PARTS_DIR / 'task-00001.jsonl', lines=True).drop(columns=['use_dlpa_weights'])
    frame.to_json(run / PARTS_DIR / 'task-00001.jsonl', orient='records', lines=True)

    with pytest.raises(ValueError, match='use_dlpa_weights'):
        paired_dlpa_comparison([run])


def test_paired_comparison_explains_a_missing_metric(three_runs: list[Path]) -> None:
    """Asking a quality-only sweep for a stability measure raises an explanation, not a bare KeyError.

    A sweep planned with ``stability_metrics: []`` records no stability measure, and the fixture runs carry only
    ov_modularity_mean, as such a sweep would.
    """
    with pytest.raises(KeyError, match='stability_metrics'):
        paired_dlpa_comparison(three_runs, metric='omega_mean')


def test_paired_comparison_still_works_for_a_present_metric(three_runs: list[Path]) -> None:
    result = paired_dlpa_comparison(three_runs, metric='ov_modularity_mean')
    assert len(result) == 2
    assert (result['delta_mean'] < 0).all()  # the standard configuration beats DLPA in the fixture
