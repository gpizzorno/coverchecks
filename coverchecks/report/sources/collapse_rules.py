"""Module for reading the collapse of covers to one membership per node, under each rule and at scale."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from statistics import fmean

from coverchecks.report.sources.comparison import SUBSETS
from coverchecks.report.sources.core import (
    BASELINE,
    MIN_DISTINCT,
    PRODUCERS,
    SCALE_SUITES,
    STABILITY_STRATA,
    _realised_mu,
    _spearman,
    method_scores,
    mixing_parameter,
    run,
)
from coverchecks.report.sources.margins import MEASURE_GAP_BANDS

# the three overlapping methods ahead of the partition baseline at the larger sizes
COLLAPSE_SCALE_METHODS: dict[str, str] = {'OSLOM': 'oslom', 'ego-splitting': 'egosplit', 'CoDA': 'coda'}
# the tolerance for considering a detected score equal to its comparison row, rounding to four decimal places
_DETECTED_TOLERANCE = 5e-5
COLLAPSE_RULES = ('first', 'largest', 'arc_majority', 'random')

for _method, _slug in COLLAPSE_SCALE_METHODS.items():
    for _suite in SCALE_SUITES:
        PRODUCERS[f'collapse_{_slug}_{_suite}.json'] = (
            f'python scripts/eval_collapse_methods.py --method {_method} --suite {_suite}-replicated --runs-dir <roots> '
            f'--per-task <n> --element <k> --out-dir <dir> for each element k, then '
            f'python scripts/eval_collapse_methods.py --merge <dir> --out runs/collapse_{_slug}_{_suite}.json'
        )


@dataclass(frozen=True)
class CollapseAtScale:
    """A method's Omega margin over the baseline before and after collapse, on the overlap subset at one size."""

    method: str
    suite: str
    graphs: int
    # the mean paired margin over the baseline's matched score, for the detected covers at the setting selected by
    # Omega and for the collapsed covers at the setting selected again on them
    detected_margin: float
    collapsed_margin: float
    # graphs with the collapsed cover scoring above the baseline, and the Wilcoxon p of the collapsed margins
    collapsed_ahead: int
    collapsed_p: float
    # the mean number of communities assigned at the selected setting to a node planted in two, pooled over those nodes
    assigned_two: float
    # membership recall and precision on the overlapping nodes (comparison paper, Equations 4 and 3), means over graphs
    membership_recall: float
    # NaN where no graph's precision is defined
    membership_precision: float


def collapse_at_scale(method: str, suite: str) -> CollapseAtScale:
    """Read the collapse test for a method at one size, on the graphs with planted overlap at mu <= 0.5.

    Arguments:
        method: a key of :data:`COLLAPSE_SCALE_METHODS`.
        suite: a key of :data:`SCALE_SUITES`.

    Raises:
        MissingResultError: if the file has not been produced.
        ValueError: if it is incomplete, or its detected scores disagree with the comparison.

    """
    from scipy.stats import wilcoxon  # noqa: PLC0415

    name = f'collapse_{COLLAPSE_SCALE_METHODS[method]}_{suite}.json'
    payload = run(name)
    if payload['method'] != method or payload['selected_only'] or len(payload['graphs']) != payload['graphs_expected']:
        msg = f'{name} is not a complete collapse file for {method}'
        raise ValueError(msg)
    _, keep = SUBSETS[-1]
    scores = {(score.method, score.stem): score for score in method_scores(suite, methods=(method, BASELINE))}
    graphs = [g for g in payload['graphs'] if keep(scores[(method, g['stem'])])]
    detected = [g['settings'][g['selected']]['detected']['omega'] for g in graphs]
    if any(
        abs(value - scores[(method, g['stem'])].gt_omega) > _DETECTED_TOLERANCE
        for value, g in zip(detected, graphs, strict=True)
    ):
        msg = f"{name}: a detected score differs from {method}'s row in {SCALE_SUITES[suite]}"
        raise ValueError(msg)
    baseline = [scores[(BASELINE, g['stem'])].gt_omega for g in graphs]
    collapsed = [
        g['settings'][g['reselected']]['collapsed']['omega'] - b for g, b in zip(graphs, baseline, strict=True)
    ]
    two = [(g['at_selected']['assigned_by_planted']['2'], g['planted_overlap'] / 100 * g['n_nodes']) for g in graphs]
    recovery = [g['at_selected']['recovery'] for g in graphs]
    precisions = [
        r['membership_precision_overlapping'] for r in recovery if r['membership_precision_overlapping'] is not None
    ]
    return CollapseAtScale(
        method=method,
        suite=suite,
        graphs=len(graphs),
        detected_margin=statistics.fmean(d - b for d, b in zip(detected, baseline, strict=True)),
        collapsed_margin=statistics.fmean(collapsed),
        collapsed_ahead=sum(c > 0 for c in collapsed),
        collapsed_p=float(wilcoxon(collapsed).pvalue),
        assigned_two=sum(a * n for a, n in two) / sum(n for _, n in two),
        membership_recall=statistics.fmean(r['membership_recall_overlapping'] for r in recovery),
        membership_precision=statistics.fmean(precisions) if precisions else math.nan,
    )


@dataclass(frozen=True)
class CollapseGap:
    """The Omega-minus-ARI gap of a method over one band of detected overlap, under every collapse rule."""

    method: str
    band: str
    cells: int
    overlap_pct: float
    # by rule, the mean over cells of seed-to-seed Omega minus seed-to-seed ARI
    gaps: dict[str, float]


def collapse_gaps(method: str = 'SLPA') -> list[CollapseGap]:
    """Return the criteria paper's Table 11 recomputed from the current covers under each collapse rule."""
    cells = [c for c in run('collapse_rules.json')['cells'] if c['method'] == method]
    rows = []
    for band, keep in MEASURE_GAP_BANDS:
        group = [c for c in cells if keep(c['detected_overlap_pct'])]
        if group:
            rows.append(
                CollapseGap(
                    method=method,
                    band=band,
                    cells=len(group),
                    overlap_pct=fmean(c['detected_overlap_pct'] for c in group),
                    gaps={rule: fmean(c['omega'] - c['ari'][rule] for c in group) for rule in COLLAPSE_RULES},
                )
            )
    return rows


@dataclass(frozen=True)
class CollapseStratum:
    """The association of the gap with detected overlap under one rule, within one mixing range and overlap level."""

    method: str
    stratum: str
    planted_overlap: float
    cells: int
    detected_overlap_pct: float
    gap: float
    # Spearman's rho between detected overlap and the gap across the mixing range's cells
    rho: float


def collapse_strata(method: str = 'SLPA', rule: str = 'first') -> list[CollapseStratum]:
    """Correlate the gap with detected overlap within each mixing range and planted-overlap level."""
    cells = [c for c in run('collapse_rules.json')['cells'] if c['method'] == method]
    realised = _realised_mu()
    rows = []
    for stratum, keep in STABILITY_STRATA[1:]:
        for planted in sorted({round(c['planted_overlap']) for c in cells}):
            group = [
                c
                for c in cells
                if round(c['planted_overlap']) == planted
                and keep(mixing_parameter(float(c['mu']), realised.get(c['stem'], math.nan)))
            ]
            if len(group) < MIN_DISTINCT:
                continue
            detected = [c['detected_overlap_pct'] for c in group]
            gaps = [c['omega'] - c['ari'][rule] for c in group]
            rows.append(
                CollapseStratum(
                    method=method,
                    stratum=stratum,
                    planted_overlap=float(planted),
                    cells=len(group),
                    detected_overlap_pct=fmean(detected),
                    gap=fmean(gaps),
                    rho=_spearman(detected, gaps) if len(set(detected)) > 1 and len(set(gaps)) > 1 else math.nan,
                )
            )
    return rows
