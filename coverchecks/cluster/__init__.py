"""Cluster execution harness for parameter sweeps of community detection methods.

Running, queuing, and collecting a sweep are `research_helpers.sweep`'s, reading this project's manifests through
`coverchecks.cluster.cli.CoverSweep`.
"""

from coverchecks.cluster.aggregate import (
    aggregate_runs,
    compare_dlpa,
    confidence_interval,
    paired_dlpa_comparison,
)
from coverchecks.cluster.grid import Manifest, combination_id, expand_grid, slice_bounds

__all__ = [
    'Manifest',
    'aggregate_runs',
    'combination_id',
    'compare_dlpa',
    'confidence_interval',
    'expand_grid',
    'paired_dlpa_comparison',
    'slice_bounds',
]
