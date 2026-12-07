"""Methods Module."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import fmean, median
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    BASELINE,
    FAMILY_METHODS,
    PRODUCERS,
    MissingResultError,
    run,
)

CRITERIA_METHODS: tuple[str, ...] = ('OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN', BASELINE)
CONTROL_LABEL = 'control'
# Rosvall and Bergstrom's walk, with recorded teleportation to nodes
INFOMAP_WALK = {'to_nodes': [True], 'recorded_teleportation': [True]}
# location of the DC-SBM planted overlapping nodes of the two-membership LFR suite, at mu <= 0.4
DCSBM_OVERLAP_BLOCKS = 'dcsbm_overlap_blocks.json'
PRODUCERS[DCSBM_OVERLAP_BLOCKS] = 'python scripts/eval_dcsbm_overlap_blocks.py'
WERW_WEIGHT_SIGNAL = 'werw_weight_signal.json'
PRODUCERS[WERW_WEIGHT_SIGNAL] = 'python scripts/eval_werw_weights.py'
SLPA_CDLIB = 'slpa_cdlib.json'
PRODUCERS[SLPA_CDLIB] = 'python scripts/validate_slpa_cdlib.py'
COMPARISON_METHODS: tuple[str, ...] = (*CRITERIA_METHODS[:-1], *FAMILY_METHODS, BASELINE)
PRINTED_METHODS: dict[str, str] = {
    'link communities': 'LinkCommunities',
    'SLPA (size shaping off)': 'SLPA (no shaping)',
}


@dataclass(frozen=True)
class InfomapGrid:
    """Infomap's grid, the same on every planted graph and on both real graphs."""

    markov_times: tuple[float, ...]
    trials: tuple[int, ...]
    seeds: int
    sweeps: int


def infomap_grid() -> InfomapGrid:
    """Read Infomap's grid from every `pinfn_`/`rinfn_` manifest, and refuse a sweep differing in grid, walk, or seeds.

    Raises:
        MissingResultError: if no sweep has been pulled.
        ValueError: if two sweeps ran different grids, or one ran another walk.

    """
    paths = sorted([*core.RUNS.glob('pinfn_infomap_*/manifest.json'), *core.RUNS.glob('rinfn_infomap_*/manifest.json')])
    if not paths:
        msg = (
            f'no Infomap sweeps under {core.RUNS}/pinfn_infomap_* or rinfn_infomap_*. '
            'Collect them with coverchecks.cluster'
        )
        raise MissingResultError(msg)
    grids = set()
    for path in paths:
        manifest = json.loads(path.read_text())
        grid = manifest['grid']
        if {key: grid.get(key) for key in INFOMAP_WALK} != INFOMAP_WALK:
            msg = f'{path.parent.name} did not run the published walk: {[grid.get(key) for key in INFOMAP_WALK]}'
            raise ValueError(msg)
        if set(grid) - set(INFOMAP_WALK) != {'markov_time', 'num_trials'}:
            msg = f'{path.parent.name} sweeps {sorted(grid)}, not the Markov time and the trials'
            raise ValueError(msg)
        grids.add(
            (
                tuple(float(x) for x in grid['markov_time']),
                tuple(int(x) for x in grid['num_trials']),
                int(manifest['n_seeds']),
            )
        )
    if len(grids) != 1:
        msg = f'the Infomap sweeps ran {len(grids)} different grids'
        raise ValueError(msg)
    [(markov_times, trials, seeds)] = grids
    return InfomapGrid(markov_times=markov_times, trials=trials, seeds=seeds, sweeps=len(paths))


@dataclass(frozen=True)
class DcsbmGrid:
    """The DC-SBM's grid of two models, the same on every planted graph and on both real graphs."""

    models: tuple[str, ...]
    seeds: int
    sweeps: int


def dcsbm_grid() -> DcsbmGrid:
    """Read the DC-SBM's grid from every `pdcs_`/`rdcs_` manifest, and refuse a sweep differing in grid or seed count.

    Raises:
        MissingResultError: if no sweep has been pulled.
        ValueError: if two sweeps ran different grids.

    """
    paths = sorted([*core.RUNS.glob('pdcs_dcsbm_*/manifest.json'), *core.RUNS.glob('rdcs_dcsbm_*/manifest.json')])
    if not paths:
        msg = f'no DC-SBM sweeps under {core.RUNS}/pdcs_dcsbm_* or rdcs_dcsbm_*. Collect them with coverchecks.cluster'
        raise MissingResultError(msg)
    grids = set()
    for path in paths:
        manifest = json.loads(path.read_text())
        if set(manifest['grid']) != {'model'}:
            msg = f'{path.parent.name} sweeps {sorted(manifest["grid"])}, not the model alone'
            raise ValueError(msg)
        grids.add((tuple(manifest['grid']['model']), int(manifest['n_seeds'])))
    if len(grids) != 1:
        msg = f'the DC-SBM sweeps ran {len(grids)} different grids'
        raise ValueError(msg)
    [(models, seeds)] = grids
    return DcsbmGrid(models=models, seeds=seeds, sweeps=len(paths))


@dataclass(frozen=True)
class OverlapBlocks:
    """The DC-SBM's groups against the planted ones, on the graphs of one mixing range."""

    graphs: int
    # the median over the graphs of the groups returned per planted community, each a mean over seeds
    k_ratio: float
    k_ratio_low: float
    k_ratio_high: float
    # the mean over the graphs of the share of planted overlapping nodes in groups of overlapping nodes alone
    share_in_own_groups: float | None
    # the number of graphs read at each form, `'flat'` or `'nested'`
    forms: dict[str, int] = dataclasses.field(default_factory=dict)


def dcsbm_overlap_blocks(*, overlap: bool, mu_max: float, mu_min: float = 0.0, reading: str) -> OverlapBlocks:
    """Summarize the DC-SBM's groups on the two-membership suite's graphs with or without planted overlap.

    Arguments:
        overlap: read the graphs with planted overlap if True, and those without if False.
        mu_max: the largest mixing parameter read, at most the producer's.
        mu_min: the smallest mixing parameter read.
        reading: `'matched'`, the form selected by the matched protocol on each graph, or `'default'`, the form with the
            shorter description.

    """
    payload = run(DCSBM_OVERLAP_BLOCKS)
    if mu_max > payload['mu_max']:
        msg = f'{DCSBM_OVERLAP_BLOCKS} reads mu <= {payload["mu_max"]}, not {mu_max}'
        raise ValueError(msg)
    if reading not in payload.get('readings', {}):
        msg = (
            f'{DCSBM_OVERLAP_BLOCKS} holds the readings {sorted(payload.get("readings", {}))}, not {reading!r}. '
            f'Rerun {PRODUCERS[DCSBM_OVERLAP_BLOCKS]}'
        )
        raise MissingResultError(msg)
    rows = [
        (r, r['readings'][reading])
        for r in payload['records']
        if mu_min <= r['mu'] <= mu_max and (r['planted_overlap_pct'] > 0) == overlap
    ]
    if not rows:
        msg = f'no graphs in {DCSBM_OVERLAP_BLOCKS} for overlap={overlap} and {mu_min} <= mu <= {mu_max}'
        raise ValueError(msg)
    ratios = [read['k_mean'] / record['planted_k'] for record, read in rows]
    shares = [read['share_in_own_groups'] for _, read in rows if read['share_in_own_groups'] is not None]
    return OverlapBlocks(
        graphs=len(rows),
        k_ratio=median(ratios),
        k_ratio_low=min(ratios),
        k_ratio_high=max(ratios),
        share_in_own_groups=fmean(shares) if shares else None,
        forms=dict(Counter(read['model'] for _, read in rows)),
    )


@dataclass(frozen=True)
class WerwWeightSignal:
    """The contrast and the degree correlation of a variant's weights, over the study's graphs and seeds."""

    variant: str
    graphs: int
    seeds: int
    # the mean weight inside planted communities over the mean weight outside, as its mean and range over the runs
    ratio: float
    ratio_low: float
    ratio_high: float
    # Pearson's r between an edge's weight and its endpoints' summed degrees, as its extremes over the runs
    correlation_low: float
    correlation_high: float


def werw_weight_signal() -> list[WerwWeightSignal]:
    """Return each variant's weight contrast and degree correlation, with the published variant first."""
    payload = run(WERW_WEIGHT_SIGNAL)
    out = []
    for variant in payload['variants']:
        rows = [row for row in payload['rows'] if row['variant'] == variant]
        ratios = [row['ratio'] for row in rows]
        correlations = [row['degree_correlation'] for row in rows]
        out.append(
            WerwWeightSignal(
                variant=variant,
                graphs=len({row['stem'] for row in rows}),
                seeds=len({row['seed'] for row in rows}),
                ratio=fmean(ratios),
                ratio_low=min(ratios),
                ratio_high=max(ratios),
                correlation_low=min(correlations),
                correlation_high=max(correlations),
            )
        )
    return out


@dataclass(frozen=True)
class SlpaCdlib:
    """A configuration of the comparison with cdlib's SLPA at one threshold, averaged over the subsamples."""

    arm: str
    threshold: float
    subsamples: int
    gt_omega: float
    gt_f1: float
    gt_onmi: float
    communities: float


def slpa_cdlib() -> tuple[str, list[SlpaCdlib]]:
    """Return cdlib's version and each configuration's mean scores at each threshold, over the subsamples.

    The configurations are `'directed'` and `'projection'`, this repository's SLPA with size shaping off, and `'cdlib'`,
    on the projection alone.
    """
    payload = run(SLPA_CDLIB)
    cells: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in payload['rows']:
        cells[row['arm'], row['threshold']].append(row)
    if {len(rows) for rows in cells.values()} != {len(payload['subsamples'])}:
        msg = f'{SLPA_CDLIB}: an arm is missing a subsample at some threshold'
        raise ValueError(msg)
    return payload['cdlib'], [
        SlpaCdlib(
            arm=arm,
            threshold=threshold,
            subsamples=len(rows),
            **{key: fmean(row[key] for row in rows) for key in ('gt_omega', 'gt_f1', 'gt_onmi', 'communities')},
        )
        for (arm, threshold), rows in sorted(cells.items())
    ]


def printed_method(method: str) -> str:
    """Return a method's printed name."""
    return PRINTED_METHODS.get(method, method)
