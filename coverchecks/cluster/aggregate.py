"""Module to aggregate sweep results across independent benchmark subsamples."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from research_helpers.sweep import collect_results, confidence_interval

from coverchecks.cluster.grid import PARAM_COLUMNS, Manifest

# columns used to identify a configuration
GROUPING_COLUMNS = [
    'threshold',
    'max_iterations',
    'min_community_size',
    'max_community_size',
    'target_size_range',
    'use_dlpa_weights',
]

DEFAULT_METRICS = [
    'ov_modularity_mean',
    'dq_modularity_mean',
    'lq_modularity_mean',
    # stability
    'omega_mean',
    'onmi_mean',
    'ari_mean',
    # accuracy
    'gt_f1_mean',
    'gt_omega_mean',
    'gt_onmi_mean',
    'n_clusters',
    'overlap_mean',
]


def _results(run_dir: str | Path) -> pd.DataFrame:
    """Return a run's results, one row per combination, without writing them."""
    return collect_results(run_dir, write=False, leading=PARAM_COLUMNS, manifest_class=Manifest)


def aggregate_runs(
    run_dirs: Sequence[str | Path],
    metrics: list[str] | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Combine per-subsample sweep results into one table with confidence intervals.

    Arguments:
        run_dirs: Run directories, one per subsample, all sharing a parameter grid
        metrics: Result columns to aggregate (default :data:`DEFAULT_METRICS`)
        confidence: Confidence level for the interval

    Returns:
        One row per parameter combination, with ``<metric>_mean``, ``<metric>_ci`` (the
        half-width), ``<metric>_sem``, and ``<metric>_n`` columns

    Raises:
        ValueError: If no results were found in any run directory

    """
    metrics = metrics or DEFAULT_METRICS

    frames = []
    for run_dir in run_dirs:
        frame = _results(run_dir)
        if frame.empty:
            print(f'warning: no results in {run_dir}, skipping')
            continue
        frame['run_dir'] = str(run_dir)
        frames.append(frame)

    if not frames:
        msg = f'No results found in any of {len(run_dirs)} run directories'
        raise ValueError(msg)

    combined = pd.concat(frames, ignore_index=True)

    # target_size_range holds lists, which cannot be a groupby key
    grouping = [c for c in GROUPING_COLUMNS if c in combined.columns]
    if 'target_size_range' in grouping:
        combined['target_size_range'] = combined['target_size_range'].astype(str)

    available = [m for m in metrics if m in combined.columns]
    missing = set(metrics) - set(available)
    if missing:
        print(f'warning: metrics absent from results and skipped: {sorted(missing)}')

    rows = []
    for key, group in combined.groupby(grouping, dropna=False):
        row = dict(zip(grouping, key if isinstance(key, tuple) else (key,), strict=True))
        row['n_subsamples'] = group['run_dir'].nunique()
        for metric in available:
            mean, half_width, sem = confidence_interval(group[metric].to_numpy(), confidence)
            row[f'{metric}_mean'] = mean
            row[f'{metric}_ci'] = half_width
            row[f'{metric}_sem'] = sem
            row[f'{metric}_n'] = int(group[metric].notna().sum())
        rows.append(row)

    return pd.DataFrame(rows).sort_values(grouping).reset_index(drop=True)


def compare_dlpa(aggregated: pd.DataFrame, metric: str = 'ov_modularity_mean') -> pd.DataFrame:
    """Compare each setting's aggregated DLPA mean to its standard mean.

    The comparison is unpaired, so it inherits the between-subsample spread, and
    :func:`paired_dlpa_comparison` pairs the configurations within each subsample.

    Arguments:
        aggregated: Output of :func:`aggregate_runs`, which must include ``use_dlpa_weights``
        metric: Result column as passed to :func:`aggregate_runs`

    Returns:
        One row per setting, with the standard value, the DLPA value, and the delta

    """
    if 'use_dlpa_weights' not in aggregated.columns:
        msg = 'aggregated results do not carry use_dlpa_weights, was it swept?'
        raise ValueError(msg)

    column = f'{metric}_mean'
    keys = [c for c in GROUPING_COLUMNS if c in aggregated.columns and c != 'use_dlpa_weights']

    standard = aggregated[~aggregated['use_dlpa_weights'].astype(bool)].set_index(keys)
    dlpa = aggregated[aggregated['use_dlpa_weights'].astype(bool)].set_index(keys)

    joined = standard[[column, f'{metric}_ci']].join(
        dlpa[[column, f'{metric}_ci']],
        lsuffix='_standard',
        rsuffix='_dlpa',
        how='inner',
    )
    joined['delta'] = joined[f'{column}_dlpa'] - joined[f'{column}_standard']
    return joined.sort_values('delta', ascending=False).reset_index()


def paired_dlpa_comparison(
    run_dirs: Sequence[str | Path],
    metric: str = 'ov_modularity_mean',
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Compare the DLPA and standard configurations as a paired difference within each subsample.

    Arguments:
        run_dirs: One run directory per subsample, all sharing a parameter grid
        metric: Result column to compare
        confidence: Confidence level for the interval on the mean difference

    Returns:
        One row per setting, with ``delta_mean`` (DLPA minus standard), ``delta_ci``
        (half-width), ``n_pairs``, and ``significant`` (whether the interval excludes zero)

    Raises:
        ValueError: If no results were found, or the DLPA configuration was not swept
        KeyError: If ``metric`` is not in the results

    """
    frames = []
    for run_dir in run_dirs:
        frame = _results(run_dir)
        if not frame.empty:
            frame['run_dir'] = str(run_dir)
            frames.append(frame)

    if not frames:
        msg = f'No results found in any of {len(run_dirs)} run directories'
        raise ValueError(msg)

    combined = pd.concat(frames, ignore_index=True)
    if 'use_dlpa_weights' not in combined.columns:
        msg = 'results do not carry use_dlpa_weights, was it swept?'
        raise ValueError(msg)

    if metric not in combined.columns:
        # usually a sweep planned with `stability_metrics: []`, not corrupt results
        available = sorted(c for c in combined.columns if c.endswith(('_mean', '_max', '_var')))
        msg = (
            f'{metric!r} is not in these results. Available: {available}. '
            f'If you expected a stability metric, check the run was not planned with '
            f'stability_metrics: [] (quality metrics only).'
        )
        raise KeyError(msg)

    if 'target_size_range' in combined.columns:
        combined['target_size_range'] = combined['target_size_range'].astype(str)

    keys = [c for c in GROUPING_COLUMNS if c in combined.columns and c != 'use_dlpa_weights']
    is_dlpa = combined['use_dlpa_weights'].astype(bool)

    standard = combined[~is_dlpa].set_index([*keys, 'run_dir'])[metric]
    dlpa = combined[is_dlpa].set_index([*keys, 'run_dir'])[metric]

    # keep only the settings measured in both configurations on the same subsample
    paired = pd.concat({'standard': standard, 'dlpa': dlpa}, axis=1, join='inner').reset_index()
    paired['delta'] = paired['dlpa'] - paired['standard']

    rows = []
    for key, group in paired.groupby(keys, dropna=False):
        mean, half_width, sem = confidence_interval(group['delta'].to_numpy(), confidence)
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
        row['standard_mean'] = float(group['standard'].mean())
        row['dlpa_mean'] = float(group['dlpa'].mean())
        row['delta_mean'] = mean
        row['delta_ci'] = half_width
        row['delta_sem'] = sem
        row['n_pairs'] = len(group)
        row['significant'] = bool(
            not np.isnan(half_width) and abs(mean) > half_width,
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values('delta_mean', ascending=False).reset_index(drop=True)
