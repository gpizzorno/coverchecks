#!/usr/bin/env python3
"""Emit harness sweep configs for the cluster campaigns.

python scripts/make_battery_configs.py --campaign weighted-battery --index windex.json
python scripts/make_battery_configs.py --campaign weight-map --index wmu05_index.json
python scripts/make_battery_configs.py --campaign realistic-battery --index wenr20_index.json
python scripts/make_battery_configs.py --campaign planted-baselines --index index.json
python scripts/make_battery_configs.py --campaign planted-all --index r01_index.json
python scripts/make_battery_configs.py --campaign realdata-configs --index index.json
python scripts/make_battery_configs.py --campaign realdata-transfer   # no index: the real graphs
python scripts/make_battery_configs.py --campaign planted-families --index index.json r01_index.json ...
python scripts/make_battery_configs.py --campaign realdata-families   # no index: the real graphs
python scripts/make_battery_configs.py --campaign planted-coda --index index.json r01_index.json ...
python scripts/make_battery_configs.py --campaign realdata-coda       # no index: the real graphs
python scripts/make_battery_configs.py --campaign planted-undirected --index index.json r01_index.json ...
python scripts/make_battery_configs.py --campaign realdata-undirected # no index: the real graphs
python scripts/make_battery_configs.py --campaign planted-infomap --index index.json r01_index.json ...
python scripts/make_battery_configs.py --campaign realdata-infomap    # no index: the real graphs
python scripts/make_battery_configs.py --campaign planted-dcsbm --index index.json r01_index.json ...
python scripts/make_battery_configs.py --campaign realdata-dcsbm      # no index: the real graphs
python scripts/make_battery_configs.py --campaign weighted-methods --index windex.json r01_windex.json ...
python scripts/make_battery_configs.py --campaign realdata-extended   # no index: the real graphs
python scripts/make_battery_configs.py --campaign realdata-undirected-extended   # the same, projected
python scripts/make_battery_configs.py --campaign realdata-undirected-oslom-threshold   # projected
python scripts/make_battery_configs.py --campaign planted-sparse --index deg5_index.json r01_deg5_index.json ...
python scripts/make_battery_configs.py --campaign realdata-subsamples   # the 20 further subsamples, fixed
python scripts/make_battery_configs.py --campaign realdata-subsamples-undirected   # the same, projected

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from coverchecks.benchmarks import LFR_DIR, LFR_LARGE_DIR, SBM_DIR

CONFIG_ROOT = Path('configs/battery')

# run-directory prefix per campaign
PREFIXES = {
    'weighted-battery': 'wbat',
    'weight-map': 'wmap',
    'realistic-battery': 'rbat',
    'planted-baselines': 'pbase',
    'planted-all': 'pall',
    'realdata-configs': 'rcfg',
    'realdata-transfer': 'rtrans',
    'planted-scaled': 'pscl',
    'planted-scaled-extended': 'psxt',
    'planted-oslom-grid': 'posl',
    'planted-extended': 'pext',
    'planted-oslom-extended': 'poxt',
    'planted-oslom-threshold': 'poth',
    'planted-oslom-top': 'potp',
    'planted-scaled-edges': 'psed',
    'weighted-extended': 'wext',
    'planted-families': 'pfam',
    'realdata-families': 'rfam',
    'planted-coda': 'pcoda',
    'realdata-coda': 'rcoda',
    'planted-undirected': 'pund',
    'realdata-undirected': 'rund',
    'planted-infomap': 'pinf',
    'realdata-infomap': 'rinf',
    'planted-infomap-nodes': 'pinfn',
    'realdata-infomap-nodes': 'rinfn',
    'planted-unit-weights': 'puw',
    'realdata-oslom-threshold': 'rthr',
    'realdata-undirected-oslom-threshold': 'rundt',
    'planted-dcsbm': 'pdcs',
    'realdata-dcsbm': 'rdcs',
    'weighted-methods': 'wmet',
    'realdata-extended': 'rext',
    'realdata-undirected-extended': 'rundx',
    'planted-sparse': 'psp',
    'realdata-subsamples': 'rsx',
    'realdata-subsamples-undirected': 'rsxu',
}

# the campaigns that run on the fixed real graphs (:data:`REALDATA_GRAPHS`)
REALDATA_CAMPAIGNS = (
    'realdata-transfer',
    'realdata-families',
    'realdata-coda',
    'realdata-undirected',
    'realdata-infomap',
    'realdata-dcsbm',
    'realdata-extended',
    'realdata-undirected-extended',
    'realdata-infomap-nodes',
    'realdata-oslom-threshold',
    'realdata-undirected-oslom-threshold',
)

# loader options a campaign's configs carry (`dataset_options`, read by `coverchecks.datasets.load_dataset`)
DATASET_OPTIONS: dict[str, dict[str, Any]] = {
    'planted-undirected': {'projection': 'undirected'},
    'realdata-undirected': {'projection': 'undirected'},
    'realdata-undirected-extended': {'projection': 'undirected'},
    'realdata-undirected-oslom-threshold': {'projection': 'undirected'},
    'realdata-subsamples-undirected': {'projection': 'undirected'},
}

# the campaigns that run on the twenty further wiki-topcats subsamples (:data:`SUBSAMPLE_GRAPHS`) and take no index
SUBSAMPLE_CAMPAIGNS = ('realdata-subsamples', 'realdata-subsamples-undirected')

# the real transfer corpora, as index rows
REALDATA_GRAPHS: list[dict[str, Any]] = [
    {'stem': 'email_eu_core', 'dataset': 'email-eu-core', 'reference': 'the 42 departments (a partition)'},
    *(
        {
            'stem': f'wikitopcats_{sub}',
            'dataset': f'wikitopcats:{sub}',
            'reference': 'Wikipedia categories (overlapping)',
        }
        for sub in ('sub00', 'sub01', 'sub02', 'sub03', 'sub04')
    ),
]
# the ``realdata-subsamples`` campaigns' graphs
SUBSAMPLE_GRAPHS: list[dict[str, Any]] = [
    {
        'stem': f'wikitopcats_ext{i:02d}',
        'dataset': f'wikitopcats:ext{i:02d}',
        'reference': 'Wikipedia categories (overlapping)',
    }
    for i in range(20)
]

WEIGHT_ARMS: list[dict[str, Any]] = [
    {'weights': 'none'},
    {'weights': 'real'},
    {'weights': 'constant'},
    *({'weights': 'permuted', 'weights_seed': seed} for seed in range(1, 6)),
]
# the views each weighted campaign crosses its detectors with
CAMPAIGN_WEIGHT_ARMS: dict[str, list[dict[str, Any]]] = {
    'weighted-battery': WEIGHT_ARMS,
    'weight-map': WEIGHT_ARMS[:2],
    'realistic-battery': WEIGHT_ARMS[:3],
    'weighted-extended': WEIGHT_ARMS,
    'weighted-methods': WEIGHT_ARMS[:2],
}
DEPTH_ARMS: list[dict[str, int]] = [
    {'runs': 3, 'higher_runs': 3},
    {'runs': 10, 'higher_runs': 50},
]
OSLOM_GRID = {'threshold': [0.05, 0.1, 0.2], 'coverage': [0.1, 0.3, 0.5, 0.7, 0.9]}
# OSLOM's documented default alone (`--oslom-grid default`)
OSLOM_DEFAULT_GRID = {'threshold': [0.1], 'coverage': [0.5]}
SLPA_SIZED_ARMS = [
    {'min_community_size': floor, 'max_community_size': 150, 'target_size_range': [30, 100]} for floor in (10, 20)
]
SLPA_RAW_ARM = {'min_community_size': None, 'max_community_size': None, 'target_size_range': None}
LEIDEN_GRID = {'resolution': [0.5, 1.0, 1.5, 2.0]}
EGO_GRID = {'local': ['components', 'leiden'], 'min_community_size': [3, 10], 'resolution': [0.5, 1.0, 1.5]}
CD_DAWN_GRID = {'rho0': [0.2, 0.3, 0.4], 'theta0': [0.3, 0.4, 0.5]}

# nodes at which the resolution grids above were designed
GRID_NODES = 1_000

# each method's grid continued past the edge the matched protocol selects on the 1,000-node suites
LEIDEN_EXTENSION = {'resolution': [2.5, 3.0, 4.0, 6.0, 8.0]}
EGO_EXTENSION = {**EGO_GRID, 'resolution': [2.0, 2.5, 3.0, 4.0, 6.0]}
SLPA_EXTENSION = {
    'threshold': [0.25, 0.3, 0.35, 0.4, 0.5],
    'max_iterations': [20],
    'size_arm': SLPA_SIZED_ARMS,
    'use_dlpa_weights': [False, True],
}
# CD-DAWN's published grid is rho0 x theta0 = {0.2, 0.3, 0.4} x {0.3, 0.4, 0.5}
# extension is two sweeps: theta0 below the grid at every rho0 of the wider range
# and rho0 beyond the grid at its theta0
CD_DAWN_EXTENSIONS = (
    ('cddawn', {'rho0': [0.1, 0.2, 0.3, 0.4, 0.5], 'theta0': [0.1, 0.2]}),
    ('cddawnr', {'rho0': [0.1, 0.5], 'theta0': [0.3, 0.4, 0.5]}),
)

# OSLOM's grid continued past its edges (campaign `planted-oslom-extended`)
OSLOM_THRESHOLD_EXTENSION = [0.025, 0.4]
OSLOM_COVERAGE_EXTENSION = [0.05, 0.95]
OSLOM_EXTENSIONS: tuple[tuple[str, dict[str, list[Any]]], ...] = (
    (
        'oslom',
        {
            'threshold': OSLOM_THRESHOLD_EXTENSION,
            'coverage': sorted([*OSLOM_COVERAGE_EXTENSION, *OSLOM_GRID['coverage']]),
        },
    ),
    ('oslomc', {'threshold': OSLOM_GRID['threshold'], 'coverage': OSLOM_COVERAGE_EXTENSION}),
)
# OSLOM's significance threshold continued past 0.4, the top of `planted-oslom-extended`
OSLOM_THRESHOLD_CONTINUATION = [0.6, 0.8, 0.9, 0.95]
OSLOM_CONTINUED: dict[str, list[Any]] = {
    'threshold': OSLOM_THRESHOLD_CONTINUATION,
    'coverage': sorted([*OSLOM_COVERAGE_EXTENSION, *OSLOM_GRID['coverage']]),
}
# OSLOM's two tops at 1,000 nodes after `planted-oslom-threshold`
OSLOM_THRESHOLD_TOP = [0.975, 0.99, 0.995, 0.999]
OSLOM_COVERAGE_TOP = [1.0]
OSLOM_POOLED_THRESHOLDS = sorted([*OSLOM_THRESHOLD_EXTENSION, *OSLOM_GRID['threshold'], *OSLOM_THRESHOLD_CONTINUATION])
OSLOM_TOPS: tuple[tuple[str, dict[str, list[Any]]], ...] = (
    (
        'oslom',
        {'threshold': OSLOM_THRESHOLD_TOP, 'coverage': sorted([*OSLOM_CONTINUED['coverage'], *OSLOM_COVERAGE_TOP])},
    ),
    ('oslomc', {'threshold': OSLOM_POOLED_THRESHOLDS, 'coverage': OSLOM_COVERAGE_TOP}),
)
# the 10,000-node suite's two open tops, continued as `planted-oslom-threshold`
OSLOM_THRESHOLD_LARGE = [0.4, *OSLOM_THRESHOLD_CONTINUATION[:2]]
EGO_TOP_CONTINUATION = {**EGO_GRID, 'resolution': [8.0, 10.0, 12.0, 16.0]}


# CPMd's settings (`coverchecks/methods/cpmd.py`)
CPMD_ARMS: list[dict[str, Any]] = [
    *({'k': k, 'k_rule': 'fixed'} for k in range(3, 21)),
    {'k': 0, 'k_rule': 'no-giant'},
]
# LinkCommunities' cuts (`coverchecks/methods/link_communities.py`)
LINKCOMM_FACTORS: list[float] = [
    0.5,
    0.6,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05,
    1.1,
    1.15,
    1.2,
    1.3,
    1.4,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.5,
    4.0,
    5.0,
]
LINKCOMM_ARMS: list[dict[str, Any]] = [{'cut': 'relative', 'factor': factor} for factor in LINKCOMM_FACTORS]
# CoDA's settings (`coverchecks/methods/coda.py`)
CODA_DIVISORS: list[float] = [round(200 / 20 ** (i / 14), 2) for i in range(15)]
CODA_ARMS: list[dict[str, Any]] = [
    *({'k_rule': 'relative', 'divisor': divisor, 'k': 0} for divisor in CODA_DIVISORS),
    {'k_rule': 'fixed', 'divisor': 0.0, 'k': 100},
]
# the authors' held-out selection of K over the stock driver's list (5-100), run as the stock driver runs it
CODA_SELECTION_ARMS: list[dict[str, Any]] = [{'k_rule': 'heldout', 'divisor': 0.0, 'k': 0}]
FAMILY_SWEEPS: list[tuple[str, str, dict[str, list[Any]]]] = [
    ('cpmd', 'cpmd', {'k_arm': CPMD_ARMS}),
    ('linkcomm', 'link_communities', {'cut_arm': LINKCOMM_ARMS, 'dirweight': [0.5]}),
]

# each method's whole 1,000-node grid
OSLOM_POOLED_GRID = {
    'threshold': sorted([*OSLOM_POOLED_THRESHOLDS, *OSLOM_THRESHOLD_TOP]),
    'coverage': sorted([*OSLOM_CONTINUED['coverage'], *OSLOM_COVERAGE_TOP]),
}
SLPA_POOLED_THRESHOLDS = sorted([0.05, 0.1, 0.15, 0.2, *SLPA_EXTENSION['threshold']])
LEIDEN_POOLED_GRID = {'resolution': sorted([*LEIDEN_GRID['resolution'], *LEIDEN_EXTENSION['resolution']])}
EGO_POOLED_GRID = {**EGO_GRID, 'resolution': sorted([*EGO_GRID['resolution'], *EGO_EXTENSION['resolution']])}
# CD-DAWN's pooled settings
CD_DAWN_POOLED_ARMS: list[dict[str, float]] = [
    {'rho0': rho0, 'theta0': theta0}
    for rho0, theta0 in sorted(
        {
            (r, t)
            for grid in (CD_DAWN_GRID, *(g for _, g in CD_DAWN_EXTENSIONS))
            for r in grid['rho0']
            for t in grid['theta0']
        },
    )
]

# SLPA's thresholds on the real graphs without its size-shaping stage, at two iteration budgets
REALDATA_SLPA_THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3]

# the real graphs' grids continued to the planted comparison's (campaigns `realdata-extended` and `realdata-undirected-extended`)
REALDATA_OSLOM_EXTENSIONS: tuple[tuple[str, dict[str, list[Any]]], ...] = (
    (
        'oslom',
        {
            'threshold': [t for t in OSLOM_POOLED_GRID['threshold'] if t not in OSLOM_GRID['threshold']],
            'coverage': OSLOM_POOLED_GRID['coverage'],
        },
    ),
    (
        'oslomc',
        {
            'threshold': OSLOM_GRID['threshold'],
            'coverage': [c for c in OSLOM_POOLED_GRID['coverage'] if c not in OSLOM_GRID['coverage']],
        },
    ),
)
REALDATA_SLPA_EXTENSION = [t for t in SLPA_POOLED_THRESHOLDS if t not in REALDATA_SLPA_THRESHOLDS]

# the `planted-undirected` sweeps on the 1,000-node suite: every method of the comparison over its pooled grid
UNDIRECTED_SWEEPS: list[tuple[str, str, dict[str, list[Any]]]] = [
    ('oslom', 'oslom', {**OSLOM_POOLED_GRID, 'werw_arm': [{'werw': 'none'}]}),
    (
        'slpa',
        'slpa',
        {
            'threshold': SLPA_POOLED_THRESHOLDS,
            'max_iterations': [20],
            'size_arm': SLPA_SIZED_ARMS,
            'use_dlpa_weights': [False],
        },
    ),
    ('egosplit', 'ego_splitting', EGO_POOLED_GRID),
    ('cddawn', 'cd_dawn', {'dawn_arm': CD_DAWN_POOLED_ARMS}),
    *FAMILY_SWEEPS,
    ('coda', 'coda', {'k_arm': CODA_ARMS}),
    ('leiden', 'leiden', LEIDEN_POOLED_GRID),
]

# Infomap's settings (`coverchecks/methods/infomap_detector.py`)
INFOMAP_MARKOV_TIMES: list[float] = [
    0.3,
    0.4,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.825,
    0.85,
    0.875,
    0.9,
    0.925,
    0.95,
    0.975,
    1.0,
    1.025,
    1.05,
    1.075,
    1.1,
    1.125,
    1.15,
    1.175,
    1.2,
    1.25,
    1.3,
    1.4,
    1.5,
]
INFOMAP_GRID: dict[str, list[Any]] = {'markov_time': INFOMAP_MARKOV_TIMES, 'num_trials': [1, 10]}
# OSLOM's thresholds below its pooled grid's lowest
REALDATA_OSLOM_LOW_THRESHOLDS = [0.0025, 0.005, 0.01]

# the WERW-Kpath transfer study's missing arm (campaign `planted-unit-weights`)
UNIT_WEIGHT_ARMS: list[dict[str, Any]] = [{'weights': 'none'}, {'weights': 'constant'}]

# Rosvall and Bergstrom's walk (2008:1121)
INFOMAP_PUBLISHED_WALK: dict[str, list[Any]] = {'to_nodes': [True], 'recorded_teleportation': [True]}

# the DC-SBM's settings (`coverchecks/methods/dcsbm.py`)
DCSBM_GRID: dict[str, list[Any]] = {'model': ['flat', 'nested']}

# seed-agreement indices
STABILITY_METRICS: dict[str, list[str]] = {
    'planted-infomap': ['omega'],
    'realdata-infomap': ['omega'],
    'planted-infomap-nodes': ['omega'],
    'realdata-infomap-nodes': ['omega'],
    'planted-dcsbm': ['omega'],
    'realdata-dcsbm': ['omega'],
}
# same by detector
METHOD_STABILITY_METRICS: dict[str, dict[str, list[str]]] = {
    'planted-sparse': {'infomap': ['omega'], 'dcsbm': ['omega']},
    'realdata-subsamples': {'infomap': ['omega'], 'dcsbm': ['omega']},
}

# `planted-sparse` sweeps
SPARSE_SWEEPS: list[tuple[str, str, dict[str, list[Any]]]] = [
    ('oslom', 'oslom', {**OSLOM_POOLED_GRID, 'werw_arm': [{'werw': 'none'}]}),
    (
        'slpa',
        'slpa',
        {
            'threshold': SLPA_POOLED_THRESHOLDS,
            'max_iterations': [20],
            'size_arm': SLPA_SIZED_ARMS,
            'use_dlpa_weights': [False, True],
        },
    ),
    ('egosplit', 'ego_splitting', EGO_POOLED_GRID),
    ('cddawn', 'cd_dawn', {'dawn_arm': CD_DAWN_POOLED_ARMS}),
    *FAMILY_SWEEPS,
    ('coda', 'coda', {'k_arm': CODA_ARMS}),
    ('leiden', 'leiden', LEIDEN_POOLED_GRID),
    ('infomap', 'infomap', {**INFOMAP_GRID, **INFOMAP_PUBLISHED_WALK}),
    ('dcsbm', 'dcsbm', DCSBM_GRID),
]


def _scaled(grid: dict[str, list[Any]], scale: float) -> dict[str, list[Any]]:
    """Return `grid` with its `resolution` values multiplied by `scale` (campaign `planted-scaled`)."""
    return {
        key: [round(value * scale, 6) for value in values] if key == 'resolution' else values
        for key, values in grid.items()
    }


# resolutions below the scaled grid's lowest, as multiples of n / 1,000 (campaign `planted-scaled-extended`)
SCALED_GAP = [0.2, 0.3, 0.4]


def _scaled_extension(
    grid: dict[str, list[Any]],
    extension: dict[str, list[Any]],
    scale: float,
) -> dict[str, list[Any]]:
    """Return the resolutions a large graph's pooled grid still lacks: the 1,000-node extension and the gap, both scaled."""
    if scale == 1:
        msg = 'at 1,000 nodes the grids are extended by campaign planted-extended'
        raise ValueError(msg)
    held = {*grid['resolution'], *_scaled(grid, scale)['resolution']}
    wanted = {*_scaled(extension, scale)['resolution'], *(round(value * scale, 6) for value in SCALED_GAP)}
    return {**grid, 'resolution': sorted(wanted - held)}


# OSLOM's published grid less its documented default
OSLOM_REST: tuple[tuple[str, dict[str, list[Any]]], ...] = (
    (
        'oslom',
        {
            'threshold': [t for t in OSLOM_GRID['threshold'] if t not in OSLOM_DEFAULT_GRID['threshold']],
            'coverage': OSLOM_GRID['coverage'],
        },
    ),
    (
        'oslomt',
        {
            'threshold': OSLOM_DEFAULT_GRID['threshold'],
            'coverage': [c for c in OSLOM_GRID['coverage'] if c not in OSLOM_DEFAULT_GRID['coverage']],
        },
    ),
)

# seeds per campaign
SEEDS = {
    'weighted-battery': 20,
    'weight-map': 5,
    'realistic-battery': 20,
    'planted-baselines': 5,
    'planted-all': 5,
    'realdata-configs': 10,
    'realdata-transfer': 5,
    'planted-scaled': 5,
    'planted-scaled-extended': 5,
    'planted-oslom-grid': 5,
    'planted-extended': 5,
    'planted-oslom-extended': 5,
    'planted-oslom-threshold': 5,
    'planted-oslom-top': 5,
    'planted-scaled-edges': 5,
    'weighted-extended': 20,
    # deterministic methods: one draw per setting
    'planted-families': 1,
    'realdata-families': 1,
    'planted-coda': 5,
    'realdata-coda': 5,
    'planted-undirected': 5,
    'realdata-undirected': 5,
    'planted-infomap': 5,
    'realdata-infomap': 5,
    'planted-dcsbm': 5,
    'realdata-dcsbm': 5,
    'weighted-methods': 20,
    'realdata-extended': 5,
    'realdata-undirected-extended': 5,
    'planted-infomap-nodes': 5,
    'realdata-infomap-nodes': 5,
    'planted-unit-weights': 5,
    'realdata-oslom-threshold': 5,
    'realdata-undirected-oslom-threshold': 5,
    'planted-sparse': 5,
    'realdata-subsamples': 5,
    'realdata-subsamples-undirected': 5,
}

# detectors that are deterministic
DETERMINISTIC = frozenset({'cpmd', 'link_communities'})


def _n_seeds(campaign: str, method: str) -> int:
    """Return the seeds a campaign runs a detector at: one for a deterministic detector, the campaign's otherwise."""
    return 1 if method in DETERMINISTIC else SEEDS[campaign]


# real-data campaigns add 20/50 to the two depths the planted campaigns use
REALDATA_DEPTH_ARMS: list[dict[str, int]] = [*DEPTH_ARMS, {'runs': 20, 'higher_runs': 50}]

# `realdata-subsamples` sweeps
SUBSAMPLE_SWEEPS: list[tuple[str, str, dict[str, list[Any]]]] = [
    (
        'oslom',
        'oslom',
        {
            'threshold': sorted([*REALDATA_OSLOM_LOW_THRESHOLDS, *OSLOM_POOLED_GRID['threshold']]),
            'coverage': OSLOM_POOLED_GRID['coverage'],
            'depth_arm': REALDATA_DEPTH_ARMS,
        },
    ),
    (
        'slparaw',
        'slpa',
        {
            'threshold': sorted([*REALDATA_SLPA_THRESHOLDS, *REALDATA_SLPA_EXTENSION]),
            'max_iterations': [20, 50],
            'size_arm': [SLPA_RAW_ARM],
            'use_dlpa_weights': [False, True],
        },
    ),
    ('leiden', 'leiden', LEIDEN_POOLED_GRID),
    ('egosplit', 'ego_splitting', EGO_POOLED_GRID),
    ('cddawn', 'cd_dawn', {'dawn_arm': CD_DAWN_POOLED_ARMS}),
    *FAMILY_SWEEPS,
    ('coda', 'coda', {'k_arm': CODA_ARMS}),
    ('infomap', 'infomap', {**INFOMAP_GRID, **INFOMAP_PUBLISHED_WALK}),
    ('dcsbm', 'dcsbm', DCSBM_GRID),
]
# `realdata-subsamples-undirected` sweeps
SUBSAMPLE_UNDIRECTED_SWEEPS: list[tuple[str, str, dict[str, list[Any]]]] = [
    (name, method, {**grid, 'use_dlpa_weights': [False]} if method == 'slpa' else grid)
    for name, method, grid in SUBSAMPLE_SWEEPS
    if method not in ('infomap', 'dcsbm')
]

# target combinations per array task, by detector
PER_TASK = {
    'oslom': 1,
    'slpa': 4,
    'leiden': 8,
    'ego_splitting': 4,
    'cd_dawn': 4,
    'cpmd': 19,
    'link_communities': 5,
    'coda': 1,
    'infomap': 6,
    'dcsbm': 1,
}


def _sweeps(  # noqa: C901, PLR0911, PLR0912, PLR0915
    campaign: str,
    *,
    weighted: bool,
    oslom_grid: str = 'paper',
    n_nodes: int = GRID_NODES,
) -> list[tuple[str, str, dict[str, list[Any]]]]:
    """Return (name, method, grid) for every detector configuration a campaign runs on one graph."""
    weights = {'weight_arm': CAMPAIGN_WEIGHT_ARMS.get(campaign, WEIGHT_ARMS)} if weighted else {}
    oslom = (
        ('oslomdef', 'oslom', {**OSLOM_DEFAULT_GRID, 'werw_arm': [{'werw': 'none'}]})
        if oslom_grid == 'default'
        else ('oslom', 'oslom', {**OSLOM_GRID, 'werw_arm': [{'werw': 'none'}]})
    )
    slpa_sized = (
        'slpa',
        'slpa',
        {
            'threshold': [0.05, 0.1, 0.15, 0.2],
            'max_iterations': [20],
            'size_arm': SLPA_SIZED_ARMS,
            'use_dlpa_weights': [False, True],
        },
    )
    leiden = ('leiden', 'leiden', LEIDEN_GRID)
    ego = ('egosplit', 'ego_splitting', EGO_GRID)
    cddawn = ('cddawn', 'cd_dawn', CD_DAWN_GRID)

    if campaign == 'weighted-battery':
        return [
            ('oslom', 'oslom', {**OSLOM_GRID, 'depth_arm': DEPTH_ARMS, **weights}),
            (
                'slpa',
                'slpa',
                {
                    'threshold': [0.05, 0.1, 0.15, 0.2],
                    'max_iterations': [20],
                    'size_arm': SLPA_SIZED_ARMS,
                    'use_dlpa_weights': [False],
                    **weights,
                },
            ),
            (
                'slparaw',
                'slpa',
                {
                    'threshold': [0.1, 0.15, 0.2, 0.3],
                    'max_iterations': [50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': [False],
                    **weights,
                },
            ),
            ('leiden', 'leiden', {**LEIDEN_GRID, **weights}),
        ]
    if campaign == 'weight-map':
        return [
            ('oslom', 'oslom', {**OSLOM_GRID, 'depth_arm': DEPTH_ARMS, **weights}),
            ('leiden', 'leiden', {**LEIDEN_GRID, **weights}),
        ]
    if campaign == 'realistic-battery':
        return [
            ('oslom', 'oslom', {**OSLOM_GRID, 'depth_arm': DEPTH_ARMS, **weights}),
            (
                'slparaw',
                'slpa',
                {
                    'threshold': [0.1, 0.15, 0.2, 0.3],
                    'max_iterations': [50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': [False],
                    **weights,
                },
            ),
            ('leiden', 'leiden', {**LEIDEN_GRID, **weights}),
        ]
    if campaign == 'planted-baselines':
        return [leiden, ego, cddawn]
    if campaign == 'planted-extended':
        return [
            ('leiden', 'leiden', LEIDEN_EXTENSION),
            ('egosplit', 'ego_splitting', EGO_EXTENSION),
            ('slpa', 'slpa', SLPA_EXTENSION),
            *((name, 'cd_dawn', grid) for name, grid in CD_DAWN_EXTENSIONS),
        ]
    if campaign == 'weighted-extended':
        # the weighted suite's partition baseline
        return [('leiden', 'leiden', {**LEIDEN_EXTENSION, **weights})]
    if campaign == 'planted-scaled':
        scale = n_nodes / GRID_NODES
        return [
            ('leiden', 'leiden', _scaled(LEIDEN_GRID, scale)),
            ('egosplit', 'ego_splitting', _scaled(EGO_GRID, scale)),
        ]
    if campaign == 'planted-scaled-extended':
        scale = n_nodes / GRID_NODES
        return [
            ('leiden', 'leiden', _scaled_extension(LEIDEN_GRID, LEIDEN_EXTENSION, scale)),
            ('egosplit', 'ego_splitting', _scaled_extension(EGO_GRID, EGO_EXTENSION, scale)),
        ]
    if campaign == 'planted-oslom-grid':
        return [(name, 'oslom', {**grid, 'werw_arm': [{'werw': 'none'}]}) for name, grid in OSLOM_REST]
    if campaign == 'planted-oslom-extended':
        return [(name, 'oslom', {**grid, 'werw_arm': [{'werw': 'none'}]}) for name, grid in OSLOM_EXTENSIONS]
    if campaign == 'planted-oslom-threshold':
        return [('oslom', 'oslom', {**OSLOM_CONTINUED, 'werw_arm': [{'werw': 'none'}]})]
    if campaign == 'planted-oslom-top':
        return [(name, 'oslom', {**grid, 'werw_arm': [{'werw': 'none'}]}) for name, grid in OSLOM_TOPS]
    if campaign == 'planted-scaled-edges':
        if n_nodes != 10 * GRID_NODES:
            msg = 'planted-scaled-edges continues the 10,000-node suite only; its grids are not the 1,000-node ones'
            raise ValueError(msg)
        return [
            (
                'oslom',
                'oslom',
                {
                    'threshold': OSLOM_THRESHOLD_LARGE,
                    'coverage': OSLOM_GRID['coverage'],
                    'werw_arm': [{'werw': 'none'}],
                },
            ),
            ('egosplit', 'ego_splitting', _scaled(EGO_TOP_CONTINUATION, n_nodes / GRID_NODES)),
        ]
    if campaign == 'planted-all':
        return [oslom, slpa_sized, leiden, ego, cddawn]
    if campaign in ('planted-families', 'realdata-families'):
        return FAMILY_SWEEPS
    if campaign == 'planted-coda':
        selection = [('codasel', 'coda', {'k_arm': CODA_SELECTION_ARMS})] if n_nodes == GRID_NODES else []
        return [('coda', 'coda', {'k_arm': CODA_ARMS}), *selection]
    if campaign == 'realdata-coda':
        return [('coda', 'coda', {'k_arm': CODA_ARMS})]
    if campaign == 'planted-undirected':
        if n_nodes != GRID_NODES:
            msg = 'planted-undirected runs the 1,000-node grids; it has no larger-graph design'
            raise ValueError(msg)
        return UNDIRECTED_SWEEPS
    if campaign == 'realdata-undirected':
        return [
            ('oslom', 'oslom', {**OSLOM_GRID, 'depth_arm': REALDATA_DEPTH_ARMS}),
            (
                'slparaw',
                'slpa',
                {
                    'threshold': REALDATA_SLPA_THRESHOLDS,
                    'max_iterations': [20, 50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': [False],
                },
            ),
            leiden,
            ego,
            cddawn,
            *FAMILY_SWEEPS,
            ('coda', 'coda', {'k_arm': CODA_ARMS}),
        ]
    if campaign in ('realdata-extended', 'realdata-undirected-extended'):
        # SLPA's direction-aware weighting is a constant on an undirected graph, so the projection runs without it
        dlpa = [False, True] if campaign == 'realdata-extended' else [False]
        return [
            *((name, 'oslom', {**grid, 'depth_arm': REALDATA_DEPTH_ARMS}) for name, grid in REALDATA_OSLOM_EXTENSIONS),
            (
                'slparaw',
                'slpa',
                {
                    'threshold': REALDATA_SLPA_EXTENSION,
                    'max_iterations': [20, 50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': dlpa,
                },
            ),
            ('leiden', 'leiden', LEIDEN_EXTENSION),
            ('egosplit', 'ego_splitting', EGO_EXTENSION),
            *((name, 'cd_dawn', grid) for name, grid in CD_DAWN_EXTENSIONS),
        ]
    if campaign in ('planted-infomap', 'realdata-infomap'):
        return [('infomap', 'infomap', INFOMAP_GRID)]
    if campaign in ('realdata-oslom-threshold', 'realdata-undirected-oslom-threshold'):
        return [
            (
                'oslomt',
                'oslom',
                {
                    'threshold': REALDATA_OSLOM_LOW_THRESHOLDS,
                    'coverage': OSLOM_POOLED_GRID['coverage'],
                    'depth_arm': REALDATA_DEPTH_ARMS,
                },
            ),
        ]
    if campaign == 'planted-unit-weights':
        if weighted:
            msg = 'planted-unit-weights runs on the unweighted two-membership suite, as the transfer study did'
            raise ValueError(msg)
        return [('oslom', 'oslom', {**OSLOM_GRID, 'weight_arm': UNIT_WEIGHT_ARMS})]
    if campaign in ('planted-infomap-nodes', 'realdata-infomap-nodes'):
        return [('infomap', 'infomap', {**INFOMAP_GRID, **INFOMAP_PUBLISHED_WALK})]
    if campaign in ('planted-dcsbm', 'realdata-dcsbm'):
        return [('dcsbm', 'dcsbm', DCSBM_GRID)]
    if campaign == 'planted-sparse':
        if n_nodes != GRID_NODES:
            msg = 'planted-sparse runs the 1,000-node grids; it has no larger-graph design'
            raise ValueError(msg)
        return SPARSE_SWEEPS
    if campaign == 'realdata-subsamples':
        return SUBSAMPLE_SWEEPS
    if campaign == 'realdata-subsamples-undirected':
        return SUBSAMPLE_UNDIRECTED_SWEEPS
    if campaign == 'weighted-methods':
        return [
            ('egosplit', 'ego_splitting', {**EGO_POOLED_GRID, **weights}),
            ('cddawn', 'cd_dawn', {'dawn_arm': CD_DAWN_POOLED_ARMS, **weights}),
        ]
    if campaign == 'realdata-transfer':
        return [
            ('oslom', 'oslom', {**OSLOM_GRID, 'depth_arm': REALDATA_DEPTH_ARMS}),
            (
                'slparaw',
                'slpa',
                {
                    'threshold': REALDATA_SLPA_THRESHOLDS,
                    'max_iterations': [20, 50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': [False, True],
                },
            ),
            leiden,
            ego,
            cddawn,
        ]
    if campaign == 'realdata-configs':
        return [
            (
                'slparaw',
                'slpa',
                {
                    'threshold': [0.1, 0.15, 0.2, 0.3],
                    'max_iterations': [50],
                    'size_arm': [SLPA_RAW_ARM],
                    'use_dlpa_weights': [False],
                },
            ),
            ('oslomd3', 'oslom', {**OSLOM_GRID, 'depth_arm': [DEPTH_ARMS[0]], 'werw_arm': [{'werw': 'none'}]}),
        ]
    msg = f'unknown campaign {campaign!r}; choose from {sorted(PREFIXES)}'
    raise ValueError(msg)


def _combinations(grid: dict[str, list[Any]]) -> int:
    total = 1
    for values in grid.values():
        total *= len(values)
    return total


def build(
    campaign: str,
    index_rows: list[dict[str, Any]],
    out_dir: Path,
    oslom_grid: str = 'paper',
) -> list[tuple[Path, str]]:
    """Write every config of a campaign for the graphs in one suite index.

    Returns:
        ``(config, run_dir)`` for each config written.

    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for row in index_rows:
        stem, weighted = row['stem'], bool(row.get('weighted'))
        if campaign in CAMPAIGN_WEIGHT_ARMS and not weighted:
            msg = f'{stem} is not weighted; the {campaign} campaign needs a weighted suite index'
            raise ValueError(msg)
        for name, method, grid in _sweeps(
            campaign,
            weighted=weighted,
            oslom_grid=oslom_grid,
            n_nodes=int(row.get('n_nodes') or GRID_NODES),
        ):
            config = {
                'method': method,
                'dataset': row['dataset'],
                **({'dataset_options': DATASET_OPTIONS[campaign]} if campaign in DATASET_OPTIONS else {}),
                'graph_label': stem,
                'n_seeds': _n_seeds(campaign, method),
                'random_seed_base': 42,
                'max_tasks': max(1, -(-_combinations(grid) // PER_TASK[method])),
                'keep_covers': True,
                'stability_metrics': (
                    METHOD_STABILITY_METRICS.get(campaign, {}).get(method)
                    or STABILITY_METRICS.get(campaign, ['omega', 'onmi_max'])
                ),
                'grid': grid,
            }
            path = out_dir / f'{name}_{stem}.yaml'
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            written.append((path, f'runs/{PREFIXES[campaign]}_{name}_{stem}'))
    return written


def write_plans(written: list[tuple[Path, str]], out_dir: Path) -> Path:
    """Write `PLAN.tsv` (for `coverchecks.cluster plan-list`) and `PLAN.sh` (one `plan` per sweep).

    Returns:
        The `PLAN.sh` path; `PLAN.tsv` is beside it.

    """
    plan = out_dir / 'PLAN.sh'
    lines = ['#!/bin/bash', 'set -euo pipefail', '']
    lines += [
        f'python -m coverchecks.cluster plan --config {config} --run-dir {run_dir}' for config, run_dir in written
    ]
    plan.write_text('\n'.join(lines) + '\n')
    (out_dir / 'PLAN.tsv').write_text(''.join(f'{config}\t{run_dir}\n' for config, run_dir in written))
    return plan


def _find_index(data_dir: Path, index: str) -> Path:
    found = [data_dir / d / index for d in (LFR_DIR, LFR_LARGE_DIR, SBM_DIR) if (data_dir / d / index).exists()]
    if len(found) != 1:
        msg = (
            f'{index} found in {len(found)} suite directories; it must name exactly one '
            f'({", ".join(str(f) for f in found) or "none"})'
        )
        raise FileNotFoundError(msg)
    return found[0]


def main() -> int:
    """Write the configs and the plan script for one campaign and one or more suite indexes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--campaign', choices=sorted(PREFIXES), required=True)
    parser.add_argument(
        '--index',
        nargs='+',
        default=None,
        help='suite index file(s), e.g. windex.json or r01_index.json; not taken by the '
        'realdata-* campaigns, whose graphs are fixed',
    )
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument(
        '--oslom-grid',
        choices=['paper', 'default'],
        default='paper',
        help="planted-all only: 'default' runs OSLOM at t 0.1, cp 0.5 alone, for the 50,000-node suite",
    )
    args = parser.parse_args()
    if args.oslom_grid == 'default' and args.campaign != 'planted-all':
        parser.error('--oslom-grid default applies to planted-all only')

    out_dir = args.out_dir or CONFIG_ROOT / args.campaign
    written: list[tuple[Path, str]] = []
    if args.campaign in REALDATA_CAMPAIGNS or args.campaign in SUBSAMPLE_CAMPAIGNS:
        if args.index:
            parser.error(f'{args.campaign} runs on the fixed real graphs; drop --index')
        graphs = SUBSAMPLE_GRAPHS if args.campaign in SUBSAMPLE_CAMPAIGNS else REALDATA_GRAPHS
        written = build(args.campaign, graphs, out_dir)
    elif not args.index:
        parser.error(f'--index is required for {args.campaign}')
    for index in args.index or []:
        rows = json.loads(_find_index(args.data_dir, index).read_text())
        written += build(args.campaign, rows, out_dir, oslom_grid=args.oslom_grid)

    plan = write_plans(written, out_dir)
    tsv = plan.with_suffix('.tsv')
    print(f'wrote {len(written)} configs, {plan} and {tsv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
