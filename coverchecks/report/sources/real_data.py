"""Module for reading the transfer to real data."""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean, median
from typing import TYPE_CHECKING, Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    ENRON_SETTING,
    FAMILY_METHODS,
    MIN_DISTINCT,
    OSLOM_DEFAULT,
    PENDING_CONTROLS,
    PRODUCERS,
    REALDATA_CONFIG_SUITES,
    SECOND_BASELINES,
    STABILITY_STRATA,
    MissingResultError,
    _by_graph,
    _spearman,
    run,
    setting_points,
)

if TYPE_CHECKING:
    from coverchecks.report.sources.core import SettingPoint


TRANSFER_METRICS = ('f1', 'omega', 'onmi')
TRANSFER_CORPORA: dict[str, str] = {
    'wiki-topcats': 'wikitopcats_comparison.json',
    'email-Eu-core': 'email_eu_comparison.json',
}
_TRANSFER_SWEEPS: dict[tuple[str, str], str] = {
    ('wiki-topcats', 'OSLOM'): 'oslom_wt_sub*',
    ('wiki-topcats', 'SLPA'): 'wtc_sub*',
    ('email-Eu-core', 'OSLOM'): 'eu_oslom',
    ('email-Eu-core', 'SLPA'): 'eu_slpa',
}
OSLOM_LOW_THRESHOLD_SWEEPS = 'rthr_oslomt_*'
TRANSFER_METHODS_ORDER: tuple[str, ...] = (
    'Leiden',
    'OSLOM',
    'SLPA (size shaping off)',
    'ego-splitting',
    'CD-DAWN',
    *FAMILY_METHODS,
)
MALL_ENRON_FILES: dict[str, str] = {
    '10/50': 'c11_undir/mall_enron_r10h50.json',
    '3/3': 'c11_undir/mall_enron_r3h3.json',
}
REALDATA_SETTINGS: dict[str, dict[str, float]] = {
    'OSLOM': {key: value for key, value in ENRON_SETTING.items() if key in ('threshold', 'coverage')},
    'SLPA': {'threshold': 0.15},
}

for _name in MALL_ENRON_FILES.values():
    PRODUCERS[_name] = 'sbatch configs/realdata/SUBMIT_mall_enron.sh   # writes runs/c11_undir/'


@dataclass(frozen=True)
class Transfer:
    """A method's grid on one transfer dataset, reduced to its best and its median setting."""

    method: str
    settings: int
    graphs: int
    # per metric, the mean over graphs at that metric's own best setting
    best: dict[str, float]
    median: dict[str, float]
    k_median: float
    # the dataset's printed name
    corpus: str = 'wiki-topcats'
    # per metric, the score at the setting chosen on the other graphs, averaged over the rotations
    # empty for a dataset of one graph
    heldout: dict[str, float] = dataclasses.field(default_factory=dict)
    # per metric, the selected setting and the grid edges it sits at, empty in a file that lacks them
    selected: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)


@dataclass(frozen=True)
class Floor:
    """A size floor applied to the selected cover, averaged over graphs and seeds."""

    floor: int
    k: float
    avg_size: float
    f1: float
    omega: float
    onmi: float


def oslom_low_thresholds() -> tuple[float, ...]:
    """Return the thresholds run below OSLOM's planted grid on the real graphs, from the sweeps' manifests.

    Raises:
        MissingResultError: if the sweeps are absent, or their manifests disagree.

    """
    grids = {
        tuple(sorted(float(t) for t in json.loads(path.read_text())['grid']['threshold']))
        for path in core.RUNS.glob(f'{OSLOM_LOW_THRESHOLD_SWEEPS}/manifest.json')
    }
    if len(grids) != 1:
        msg = f'the manifests of runs/{OSLOM_LOW_THRESHOLD_SWEEPS} give {len(grids)} threshold grids; one is expected'
        raise MissingResultError(msg)
    [grid] = grids
    return grid


def transfer_seeds() -> dict[tuple[str, str], int]:
    """Return the seed count of each sweep behind the comparison paper's Table 14, by dataset and method.

    Raises:
        MissingResultError: if a sweep's manifests are absent or disagree.

    """
    seeds: dict[tuple[str, str], int] = {}
    for key, pattern in _TRANSFER_SWEEPS.items():
        counts = {int(json.loads(path.read_text())['n_seeds']) for path in core.RUNS.glob(f'{pattern}/manifest.json')}
        if len(counts) != 1:
            msg = f'the manifests of runs/{pattern} give {sorted(counts)} seed counts; one is expected'
            raise MissingResultError(msg)
        [seeds[key]] = counts
    return seeds


def transfer(corpus: str = 'wiki-topcats') -> list[Transfer]:
    """Return both methods on one transfer dataset, with the better-scoring method first.

    Arguments:
        corpus: a key of :data:`TRANSFER_CORPORA`.

    Returns:
        One :class:`Transfer` per method.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    payload = run(TRANSFER_CORPORA[corpus])
    rows = [
        Transfer(
            method=method,
            settings=int(summary['settings']),
            graphs=int(summary['graphs']),
            best={metric: float(summary['best'][metric]) for metric in TRANSFER_METRICS},
            median={metric: float(summary['median'][metric]) for metric in TRANSFER_METRICS},
            k_median=float(summary['k_median']),
            corpus=corpus,
            heldout={
                metric: float(value) for metric, value in (summary.get('heldout') or {}).items() if value is not None
            },
        )
        for method, summary in payload['methods'].items()
    ]
    return sorted(rows, key=lambda r: r.best['f1'], reverse=True)


def transfer_methods(
    corpus: str = 'wiki-topcats', *, controls: bool = False, first_five: bool = False
) -> list[Transfer]:
    """Return every method of the `c7_methods` block on one transfer dataset, in :data:`TRANSFER_METHODS_ORDER`.

    Its OSLOM row spans three search depths, so it is not the OSLOM row of :func:`transfer`.

    Arguments:
        corpus: a key of :data:`TRANSFER_CORPORA`.
        controls: also return the controls of :data:`SECOND_BASELINES`, after the rest.
        first_five: read wiki-topcats on its first five subsamples alone (`c7_methods_five`), where the default is
            the 25 pooled.

    Raises:
        MissingResultError: if the comparison has no `c7_methods` block.

    """
    payload = run(TRANSFER_CORPORA[corpus])
    if 'c7_methods' not in payload:
        producer = PRODUCERS.get(TRANSFER_CORPORA[corpus], 'its producer')
        msg = f'{TRANSFER_CORPORA[corpus]} has no c7_methods block; re-run {producer}'
        raise MissingResultError(msg)
    methods = payload['c7_methods_five' if first_five else 'c7_methods']
    return [
        Transfer(
            method=method,
            settings=int(methods[method]['settings']),
            graphs=int(methods[method]['graphs']),
            best={metric: float(methods[method]['best'][metric]) for metric in TRANSFER_METRICS},
            median={metric: float(methods[method]['median'][metric]) for metric in TRANSFER_METRICS},
            k_median=float(methods[method]['k_median']),
            corpus=corpus,
            heldout={metric: float(value) for metric, value in methods[method]['heldout'].items() if value is not None},
            selected=methods[method].get('selected', {}),
        )
        for method in (*TRANSFER_METHODS_ORDER, *(SECOND_BASELINES if controls else ()))
        if method in methods or method not in (*FAMILY_METHODS, *SECOND_BASELINES, *PENDING_CONTROLS)
    ]


def transfer_projection(corpus: str = 'wiki-topcats') -> list[Transfer]:
    """Return every method on the undirected projection of one transfer dataset, in :data:`TRANSFER_METHODS_ORDER`.

    Raises:
        MissingResultError: if the comparison has no `undirected_methods` block.

    """
    payload = run(TRANSFER_CORPORA[corpus])
    if 'undirected_methods' not in payload:
        producer = PRODUCERS.get(TRANSFER_CORPORA[corpus], 'its producer')
        msg = f'{TRANSFER_CORPORA[corpus]} has no undirected_methods block (the rund_ sweeps); re-run {producer}'
        raise MissingResultError(msg)
    methods = payload['undirected_methods']
    return [
        Transfer(
            method=method,
            settings=int(methods[method]['settings']),
            graphs=int(methods[method]['graphs']),
            best={metric: float(methods[method]['best'][metric]) for metric in TRANSFER_METRICS},
            median={metric: float(methods[method]['median'][metric]) for metric in TRANSFER_METRICS},
            k_median=float(methods[method]['k_median']),
            corpus=corpus,
            heldout={metric: float(value) for metric, value in methods[method]['heldout'].items() if value is not None},
            selected=methods[method].get('selected', {}),
        )
        for method in TRANSFER_METHODS_ORDER
    ]


def oslom_depth_accuracy(corpus: str = 'wiki-topcats') -> dict[str, dict[str, dict[str, float]]]:
    """Return OSLOM's accuracy at each search depth, as depth -> metric -> best, median, and mean over its settings."""
    return run(TRANSFER_CORPORA[corpus])['c7_methods']['OSLOM']['by_depth']


def transfer_by_graph(
    reading: str = 'at_selected', metric: str = 'omega', *, first_five: bool = False, projected: bool = False
) -> dict[str, dict[str, float]]:
    """Return each method's score on each wiki-topcats subsample, as method -> subsample -> score.

    Arguments:
        reading: `at_selected`, the setting selected over all the subsamples, or `heldout`, the setting selected on the
            others.
        metric: one of :data:`TRANSFER_METRICS`.
        first_five: read the first five subsamples alone, where the default is the 25.
        projected: read the undirected projections of the 25, where the default is the directed graphs.

    Raises:
        ValueError: if both `first_five` and `projected` are asked for.

    """
    if first_five and projected:
        msg = "the comparison keeps no summary of the first five subsamples' projections alone"
        raise ValueError(msg)
    block_name = 'undirected_methods' if projected else 'c7_methods_five' if first_five else 'c7_methods'
    methods = run(TRANSFER_CORPORA['wiki-topcats'])[block_name]
    return {
        method: {
            stem.removeprefix('wikitopcats_'): float(score)
            for stem, score in block['per_graph'][metric][reading].items()
        }
        for method, block in methods.items()
    }


def transfer_shared_articles(*, projected: bool = False) -> dict[str, Any]:
    """Return the pooled wiki-topcats comparison read with the subsamples' shared articles allowed for.

    The block counts the pairs of subsamples that share more than four articles, and holds each method's scores
    under held-out selection that never chooses on a subsample sharing articles with the one scored, and on the
    subsamples left when the overlapping ones are dropped. With `projected`, it is read on the undirected projections.
    """
    return run(TRANSFER_CORPORA['wiki-topcats'])['undirected_shared_articles' if projected else 'c7_shared_articles']


def planted_communities(corpus: str = 'wiki-topcats', *, pooled: bool = False) -> tuple[int, int]:
    """Return the smallest and largest reference community count over a dataset's graphs.

    Arguments:
        corpus: a key of :data:`TRANSFER_CORPORA`.
        pooled: read the graphs of the every-method comparison (wiki-topcats' 25), not the first five.

    Returns:
        The minimum and maximum.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    payload = run(TRANSFER_CORPORA[corpus])
    planted = (payload.get('c7_planted_k') or payload['planted_k'] if pooled else payload['planted_k']).values()
    return min(planted), max(planted)


def size_floor() -> list[Floor]:
    """Return the selected OSLOM cover re-scored at each size floor.

    Returns:
        One :class:`Floor` per floor, ascending.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    return [
        Floor(
            floor=int(row['floor']),
            k=float(row['k']),
            avg_size=float(row['avg_size']),
            f1=float(row['f1']),
            omega=float(row['omega']),
            onmi=float(row['onmi']),
        )
        for row in run('wikitopcats_comparison.json')['floors']
    ]


@dataclass(frozen=True)
class MallLevel:
    """A level of OSLOM's hierarchy on SNAP's email-Enron, over the seeds that reached it."""

    depth: str
    level: int
    seeds: int
    k_min: int
    k_max: int
    # the means over those seeds of the communities above the size floor and of the share with five or fewer members
    k_above_floor: float
    debris_pct: float


def mall_levels(depth: str = '10/50') -> list[MallLevel]:
    """Return every level of the hierarchy at one search depth, from the shallowest.

    Raises:
        ValueError: if the run is unfinished or went through another binary.

    """
    payload = run(MALL_ENRON_FILES[depth])
    if not payload.get('complete') or payload['oslom_binary'] != 'oslom_undir':
        msg = f'{MALL_ENRON_FILES[depth]} is unfinished or not oslom_undir'
        raise ValueError(msg)
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in payload['records']:
        for level in record['levels']:
            by_level[int(level['level'])].append(level)
    return [
        MallLevel(
            depth=depth,
            level=level,
            seeds=len(rows),
            k_min=min(int(r['k']) for r in rows),
            k_max=max(int(r['k']) for r in rows),
            k_above_floor=fmean(float(r['k_above_floor']) for r in rows),
            debris_pct=fmean(float(r['debris_pct']) for r in rows),
        )
        for level, rows in sorted(by_level.items())
    ]


@dataclass(frozen=True)
class WikiTopcatsDebris:
    """The covers the comparison paper's Table 15 re-scores, and four readings of OSLOM's very small communities."""

    # subsample -> (threshold, coverage) of the setting Table 15's covers come from, each graph's best `gt_omega_mean`
    selected: dict[str, tuple[float, float]]
    # at floor 1 on Table 15's own covers, as a mean over seeds and then subsamples
    table13: float
    # at OSLOM's default setting, at the median over its settings, and the range over settings
    default: float
    median_over_settings: float
    low: float
    high: float
    # OSLOM's median over settings of the grid-averaged community count
    table12_k_median: float
    table13_k: float


def wikitopcats_debris() -> WikiTopcatsDebris:
    """Read the provenance of the comparison paper's Table 15, and OSLOM's very small communities on wiki-topcats."""
    payload = run('wikitopcats_comparison.json')
    if 'oslom_debris' not in payload:
        msg = (
            f'wikitopcats_comparison.json has no oslom_debris block; re-run: {PRODUCERS["wikitopcats_comparison.json"]}'
        )
        raise MissingResultError(msg)
    by_setting: dict[tuple[float, float], list[float]] = defaultdict(list)
    for record in payload['oslom_debris'].values():
        for setting in record['by_setting'].values():
            by_setting[setting['threshold'], setting['coverage']].append(setting['debris_pct'])
    means = {key: fmean(values) for key, values in by_setting.items()}
    [floor_one] = [row for row in payload['floors'] if int(row['floor']) == 1]
    return WikiTopcatsDebris(
        selected={
            stem: (r['selected']['threshold'], r['selected']['coverage']) for stem, r in payload['oslom_debris'].items()
        },
        table13=float(floor_one['debris_pct']),
        default=means[OSLOM_DEFAULT],
        median_over_settings=median(means.values()),
        low=min(means.values()),
        high=max(means.values()),
        table12_k_median=float(payload['methods']['OSLOM']['k_median']),
        table13_k=float(floor_one['k']),
    )


@dataclass(frozen=True)
class RealdataConfigCell:
    """The two real-data configurations on a planted family and side of the boundary, each at its own setting."""

    suite: str
    stratum: str
    graphs: int
    # method -> mean over its graphs of the share of very small communities (percent), stability, and accuracy
    debris: dict[str, float]
    stability: dict[str, float]
    accuracy: dict[str, float]
    # graphs on which the more stable configuration is also the more accurate, of those on which both differ
    stable_right: int
    compared: int
    # Spearman's rho over both configurations' graphs pooled
    rho_debris_stability: float
    rho_debris_accuracy: float
    # median over graphs of rho(very small share, stability) across SLPA's own thresholds, None if none can be ranked
    within_slpa: float | None
    # seeds behind every stability and accuracy figure
    seeds: int = 0


def _at(point: SettingPoint, wanted: dict[str, float]) -> bool:
    setting = dict(point.setting)
    return all(abs(float(setting[key]) - value) < 1e-9 for key, value in wanted.items())  # noqa: PLR2004


def realdata_configs() -> list[RealdataConfigCell]:
    """Read the real graphs' configurations on every planted family."""
    cells = []
    for suite in REALDATA_CONFIG_SUITES:
        points = setting_points(f'{suite}-realdata')
        [seeds] = {int(row['n_seeds']) for row in run(REALDATA_CONFIG_SUITES[suite])['rows']}
        for stratum, keep in STABILITY_STRATA[1:]:
            chosen = {
                method: {p.stem: p for p in points if p.method == method and keep(p.mixing) and _at(p, wanted)}
                for method, wanted in REALDATA_SETTINGS.items()
            }
            stems = sorted(set.intersection(*(set(by_stem) for by_stem in chosen.values())))
            if not stems:
                continue
            first, second = (chosen[method] for method in REALDATA_SETTINGS)
            differ = [
                s
                for s in stems
                if first[s].stability != second[s].stability and first[s].accuracy != second[s].accuracy
            ]
            right = sum(
                (first[s].stability > second[s].stability) == (first[s].accuracy > second[s].accuracy) for s in differ
            )
            pooled = [by_stem[s] for by_stem in chosen.values() for s in stems]
            within = [
                _spearman([p.debris_pct for p in graph], [p.stability for p in graph])  # ty: ignore[invalid-argument-type]
                for stem, graph in _by_graph(
                    [p for p in points if p.method == 'SLPA' and keep(p.mixing)], 'SLPA'
                ).items()
                if len({p.debris_pct for p in graph}) >= MIN_DISTINCT
                and len({p.stability for p in graph}) >= MIN_DISTINCT
            ]
            cells.append(
                RealdataConfigCell(
                    suite=suite,
                    stratum=stratum,
                    graphs=len(stems),
                    debris={m: fmean(chosen[m][s].debris_pct for s in stems) for m in chosen},  # ty: ignore[invalid-argument-type]
                    stability={m: fmean(chosen[m][s].stability for s in stems) for m in chosen},
                    accuracy={m: fmean(chosen[m][s].accuracy for s in stems) for m in chosen},
                    stable_right=right,
                    compared=len(differ),
                    rho_debris_stability=_spearman([p.debris_pct for p in pooled], [p.stability for p in pooled]),  # ty: ignore[invalid-argument-type]
                    rho_debris_accuracy=_spearman([p.debris_pct for p in pooled], [p.accuracy for p in pooled]),  # ty: ignore[invalid-argument-type]
                    within_slpa=median(within) if within else None,
                    seeds=seeds,
                )
            )
    return cells
