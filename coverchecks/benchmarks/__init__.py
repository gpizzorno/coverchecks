"""Interface for benchmark construction and access."""

from coverchecks.benchmarks.lfr import LFR_DIR, LFR_LARGE_DIR, LFRBenchmark, generate_lfr, load_lfr
from coverchecks.benchmarks.sbm import SBM_DIR, generate_sbm, load_sbm
from coverchecks.benchmarks.wikitopcats import (
    Subsample,
    build_subsamples,
    induce_subgraphs,
    load_categories,
    load_subsample,
    select_categories,
)

__all__ = [
    'LFR_DIR',
    'LFR_LARGE_DIR',
    'SBM_DIR',
    'LFRBenchmark',
    'Subsample',
    'build_subsamples',
    'generate_lfr',
    'generate_sbm',
    'induce_subgraphs',
    'load_categories',
    'load_lfr',
    'load_sbm',
    'load_subsample',
    'select_categories',
]
