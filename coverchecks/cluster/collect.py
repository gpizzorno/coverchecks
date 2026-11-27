"""Utilities to manage runs and their results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from research_helpers.sweep import PARTS_DIR, array_spec, read_parts
from research_helpers.sweep.collect import _write_parquet

from coverchecks.cluster.grid import Manifest, slice_bounds

# columns that identify the configuration
PARAM_COLUMNS = [
    'combination_id',
    'graph_label',
    'threshold',
    'max_iterations',
    'min_community_size',
    'max_community_size',
    'target_size_range',
    'use_dlpa_weights',
    'n_seeds',
]


def collect_results(run_dir: str | Path, write: bool = True) -> pd.DataFrame:  # noqa: FBT001
    """Merge part files into a DataFrame, de-duplicating by combination ID.

    Arguments:
        run_dir: Run directory
        write: Also write results.parquet and results.csv into the run directory

    Returns:
        DataFrame of results, one row per parameter combination

    """
    run_dir = Path(run_dir)
    records = read_parts(run_dir)
    if not records:
        return pd.DataFrame()

    frame = pd.DataFrame(records)
    if 'combination_id' in frame:
        frame = frame.drop_duplicates(subset='combination_id', keep='last')

    leading = [c for c in PARAM_COLUMNS if c in frame.columns]
    frame = frame[leading + [c for c in frame.columns if c not in leading]]

    # sort on the scalar parameter columns only
    sort_columns = [
        c
        for c in leading
        if c not in {'combination_id', 'graph_label'} and not frame[c].map(lambda v: isinstance(v, list)).any()
    ]
    if sort_columns:
        frame = frame.sort_values(sort_columns, kind='stable')
    frame = frame.reset_index(drop=True)

    if write:
        frame.to_csv(run_dir / 'results.csv', index=False)
        _write_parquet(frame, run_dir)

    return frame


def missing_task_indices(run_dir: str | Path) -> list[int]:
    """Return the 1-based array indices with slices that have no results yet.

    Arguments:
        run_dir: Run directory containing the manifest

    Returns:
        Sorted 1-based task indices with at least one unfinished combination

    """
    run_dir = Path(run_dir)
    manifest = Manifest.load(run_dir)
    records = read_parts(run_dir) if (run_dir / PARTS_DIR).exists() else []
    done_ids = {r.get('combination_id') for r in records} - {None}

    missing = []
    for task_index in range(1, manifest.n_tasks + 1):
        start, end = slice_bounds(manifest.n_combinations, manifest.n_tasks, task_index)
        assigned = manifest.combinations[start:end]
        if any(c['combination_id'] not in done_ids for c in assigned):
            missing.append(task_index)
    return missing


def run_status(run_dir: str | Path) -> dict[str, Any]:
    """Report how much of a planned sweep has completed."""
    run_dir = Path(run_dir)
    manifest = Manifest.load(run_dir)
    records = read_parts(run_dir) if (run_dir / PARTS_DIR).exists() else []
    done_ids = {r.get('combination_id') for r in records}
    done = len(done_ids - {None})
    runtimes = [r['runtime_seconds'] for r in records if 'runtime_seconds' in r]

    status: dict[str, Any] = {
        'planned': manifest.n_combinations,
        'completed': done,
        'remaining': manifest.n_combinations - done,
        'percent': round(100 * done / manifest.n_combinations, 1) if manifest.n_combinations else 0.0,
        'mean_runtime_seconds': round(sum(runtimes) / len(runtimes), 2) if runtimes else 0.0,
        'total_cpu_seconds': round(sum(runtimes), 1),
    }

    # an unfinished run names the array indices to resubmit
    if status['remaining']:
        status['manifest_n_tasks'] = manifest.n_tasks
        status['unfinished_tasks'] = array_spec(missing_task_indices(run_dir))
    return status
