"""Cluster execution harness for parameter sweeps of community detection methods."""

from coverchecks.cluster.aggregate import (
    aggregate_runs,
    compare_dlpa,
    confidence_interval,
    paired_dlpa_comparison,
)
from coverchecks.cluster.collect import collect_results
from coverchecks.cluster.grid import Manifest, combination_id, expand_grid, slice_bounds
from coverchecks.cluster.runner import run_slice

__all__ = [
    'Manifest',
    'aggregate_runs',
    'collect_results',
    'combination_id',
    'compare_dlpa',
    'confidence_interval',
    'expand_grid',
    'paired_dlpa_comparison',
    'run_slice',
    'slice_bounds',
]
