"""Module for reading stability across settings."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean, median
from typing import TYPE_CHECKING, cast

from coverchecks.report.sources.core import (
    BASELINE,
    MIN_DISTINCT,
    PRODUCERS,
    REALDATA_CONFIG_SUITES,
    STABILITY_STRATA,
    STABILITY_SUITES,
    MissingResultError,
    _by_graph,
    _spearman,
    method_scores,
    setting_points,
)

if TYPE_CHECKING:
    from coverchecks.report.sources.core import SettingPoint

# the available reductions for selecting a method's setting on a graph
REDUCTIONS = ('best', 'median')

for _flag, _files in (('replicated', STABILITY_SUITES), ('realdata', REALDATA_CONFIG_SUITES)):
    for _suite, _file in _files.items():
        PRODUCERS[_file] = f'python scripts/analyse_stability_accuracy.py --suite {_suite}-{_flag}'


def selected_points(suite: str = 'lfr-om2', method: str = BASELINE) -> list[SettingPoint]:
    """Return a method's point on each graph at the setting the matched protocol selects.

    Where settings tie on Omega, the point is the first tied setting's, so its community count can differ from
    :attr:`Score.k_selected`, which averages over all of them.

    Arguments:
        suite: a family in both :data:`COMPARISON_SUITES` and :data:`STABILITY_SUITES`.
        method: the method whose selected covers are wanted.

    Returns:
        One point per graph, in the order of the comparison.

    Raises:
        MissingResultError: if the comparison lacks the selected setting, or the analysis lacks that setting's row.

    """
    points = {(p.stem, p.setting): p for p in setting_points(suite) if p.method == method}
    selected = []
    for score in method_scores(suite, methods=(method,)):
        if score.method != method:
            continue
        point = points.get((score.stem, score.selected_setting))
        if point is None:
            msg = (
                f'{suite}: no stability point for {method} on {score.stem} at {dict(score.selected_setting)}; '
                f'rerun {PRODUCERS[STABILITY_SUITES[suite]]}'
            )
            raise MissingResultError(msg)
        selected.append(point)
    return selected


def _rank_or_none(xs: list[float], ys: list[float]) -> float | None:
    """Return Spearman's rho, or None where either side has fewer than :data:`MIN_DISTINCT` distinct values."""
    if len(set(xs)) < MIN_DISTINCT or len(set(ys)) < MIN_DISTINCT:
        return None
    return _spearman(xs, ys)


@dataclass(frozen=True)
class SettingCorrelation:
    """The rank correlations of stability and of Q_ov with accuracy across a method's settings on one graph."""

    method: str
    stem: str
    mu: float
    planted_overlap: float
    settings: int
    # Spearman's rho across the settings, None where either side cannot be ranked
    rho_stability: float | None
    rho_q_ov: float | None
    # stability against the share of very small communities, None where that share does not vary
    rho_debris: float | None
    # the graph's best accuracy minus that of its most stable setting
    # settings tied on stability contribute their mean accuracy
    selection_cost: float

    @property
    def ranked(self) -> bool:
        """Return whether stability and accuracy can both be ranked on this graph."""
        return self.rho_stability is not None


def setting_correlations(method: str, suite: str = 'lfr-om2', *, control_only: bool = True) -> list[SettingCorrelation]:
    """Rank a method's settings on each graph by stability and by Q_ov, and compare with accuracy.

    Arguments:
        method: a sweep method, such as ``'OSLOM'``.
        suite: a key of :data:`STABILITY_SUITES`.
        control_only: False to rank the WERW configurations beside the control, as one set of settings.

    Returns:
        One row per graph, by mixing parameter then planted overlap.

    """
    rows = []
    for stem, points in _by_graph(setting_points(suite, control_only=control_only), method).items():
        accuracy = [p.accuracy for p in points]
        stability = [p.stability for p in points]
        top = max(stability)
        chosen = [p.accuracy for p in points if p.stability == top]
        debris = [p.debris_pct for p in points]
        rows.append(
            SettingCorrelation(
                method=method,
                stem=stem,
                mu=points[0].mixing,
                planted_overlap=points[0].planted_overlap,
                settings=len(points),
                rho_stability=_rank_or_none(stability, accuracy),
                rho_q_ov=(
                    _rank_or_none([p.q_ov for p in points], accuracy)
                    if _rank_or_none(stability, accuracy) is not None
                    else None
                ),
                rho_debris=(_rank_or_none(stability, cast('list[float]', debris)) if None not in debris else None),
                selection_cost=max(accuracy) - fmean(chosen),
            )
        )
    return sorted(rows, key=lambda r: (r.mu, r.planted_overlap, r.stem))


@dataclass(frozen=True)
class CorrelationSummary:
    """A summary of whether stability and Q_ov rank a method's settings as accuracy does, over one mixing range."""

    method: str
    suite: str
    stratum: str
    # graphs on which stability and accuracy can both be ranked
    graphs: int
    rho_stability: float
    stability_negative: int
    rho_q_ov: float
    q_ov_negative: int
    # accuracy lost by choosing each graph's most stable setting
    cost_median: float
    cost_max: float


def correlation_summary(
    method: str, suite: str = 'lfr-om2', stratum: str = 'all', *, control_only: bool = True
) -> CorrelationSummary | None:
    """Summarize :func:`setting_correlations` over a mixing range, as medians and counts of negative values.

    Returns:
        The summary, or None where no graph of the mixing range can be ranked.

    """
    keep = dict(STABILITY_STRATA)[stratum]
    rows = [r for r in setting_correlations(method, suite, control_only=control_only) if r.ranked and keep(r.mu)]
    if not rows:
        return None
    stability = cast('list[float]', [r.rho_stability for r in rows])
    q_ov = [r.rho_q_ov for r in rows if r.rho_q_ov is not None]
    costs = [r.selection_cost for r in rows]
    return CorrelationSummary(
        method=method,
        suite=suite,
        stratum=stratum,
        graphs=len(rows),
        rho_stability=median(stability),
        stability_negative=sum(1 for v in stability if v < 0),
        rho_q_ov=median(q_ov) if q_ov else math.nan,
        q_ov_negative=sum(1 for v in q_ov if v < 0),
        cost_median=median(costs),
        cost_max=max(costs),
    )


@dataclass(frozen=True)
class MethodChoice:
    """The method that stability and Q_ov would each choose of two on a graph, and the more accurate of the two."""

    stem: str
    mu: float
    planted_overlap: float
    methods: tuple[str, str]
    accuracy: tuple[float, float]
    stability: tuple[float, float]
    q_ov: tuple[float, float]

    @property
    def tied(self) -> bool:
        """Return whether the two are equally accurate."""
        return self.accuracy[0] == self.accuracy[1]

    def _right(self, values: tuple[float, float]) -> bool | None:
        if self.tied:
            return None
        return (values[0] > values[1]) == (self.accuracy[0] > self.accuracy[1])

    @property
    def stability_right(self) -> bool | None:
        """Return whether the more stable method is the more accurate, or None on an accuracy tie."""
        return self._right(self.stability)

    @property
    def q_ov_right(self) -> bool | None:
        """Return whether the method with the higher Q_ov is the more accurate, or None on an accuracy tie."""
        return self._right(self.q_ov)


def _reduced(points: list[SettingPoint], reduction: str) -> tuple[float, float, float]:
    """Return the accuracy, stability, and Q_ov of a method's chosen setting on a graph.

    Settings tied at the chosen accuracy are averaged.
    """
    accuracies = sorted(p.accuracy for p in points)
    if reduction == 'best':
        target = accuracies[-1]
    elif reduction == 'median':
        target = accuracies[len(accuracies) // 2]
    else:
        msg = f'unknown reduction {reduction!r}; choose from {", ".join(REDUCTIONS)}'
        raise ValueError(msg)
    chosen = [p for p in points if p.accuracy == target]
    return target, fmean(p.stability for p in chosen), fmean(p.q_ov for p in chosen)


def method_choices(
    first: str = 'OSLOM', second: str = 'SLPA', suite: str = 'lfr-om2', reduction: str = 'best'
) -> list[MethodChoice]:
    """Pair two methods graph by graph and record what each reference-free quantity would choose.

    Arguments:
        first: one sweep method.
        second: the other sweep method.
        suite: a key of :data:`STABILITY_SUITES`.
        reduction: one of :data:`REDUCTIONS`.

    Returns:
        One choice per graph both methods were run on, by mixing parameter then planted overlap.

    """
    points = setting_points(suite)
    mine, theirs = _by_graph(points, first), _by_graph(points, second)
    choices = []
    for stem in sorted(set(mine) & set(theirs)):
        a, b = _reduced(mine[stem], reduction), _reduced(theirs[stem], reduction)
        choices.append(
            MethodChoice(
                stem=stem,
                mu=mine[stem][0].mixing,
                planted_overlap=mine[stem][0].planted_overlap,
                methods=(first, second),
                accuracy=(a[0], b[0]),
                stability=(a[1], b[1]),
                q_ov=(a[2], b[2]),
            )
        )
    return sorted(choices, key=lambda c: (c.mu, c.planted_overlap, c.stem))


@dataclass(frozen=True)
class ChoiceSummary:
    """The number of graphs on which stability and Q_ov choose the more accurate of two methods, in a mixing range."""

    suite: str
    reduction: str
    stratum: str
    methods: tuple[str, str]
    # graphs compared, accuracy ties excluded
    graphs: int
    ties: int
    stability_right: int
    q_ov_right: int
    both_wrong: int


def choice_summary(
    first: str = 'OSLOM', second: str = 'SLPA', suite: str = 'lfr-om2', reduction: str = 'best', stratum: str = 'all'
) -> ChoiceSummary:
    """Count :func:`method_choices` over a mixing range."""
    keep = dict(STABILITY_STRATA)[stratum]
    choices = [c for c in method_choices(first, second, suite, reduction) if keep(c.mu)]
    decided = [c for c in choices if not c.tied]
    return ChoiceSummary(
        suite=suite,
        reduction=reduction,
        stratum=stratum,
        methods=(first, second),
        graphs=len(decided),
        ties=len(choices) - len(decided),
        stability_right=sum(1 for c in decided if c.stability_right),
        q_ov_right=sum(1 for c in decided if c.q_ov_right),
        both_wrong=sum(1 for c in decided if not c.stability_right and not c.q_ov_right),
    )


@dataclass(frozen=True)
class RegimeCell:
    """A method at one mixing parameter, averaged over every setting of every graph there."""

    method: str
    suite: str
    mu: float
    points: int
    accuracy: float
    stability: float
    q_ov: float
    # None where the sweeps kept no covers
    debris_pct: float | None
    k: float


def stability_regime(method: str, suite: str = 'lfr-om2') -> list[RegimeCell]:
    """Return mean accuracy, stability, Q_ov, share of very small communities, and community count by mixing parameter.

    Returns:
        One entry per mixing parameter, ascending.

    """
    grouped: dict[float, list[SettingPoint]] = defaultdict(list)
    for point in setting_points(suite):
        if point.method == method:
            grouped[point.mu].append(point)
    cells = []
    for mu, points in sorted(grouped.items()):
        debris = [p.debris_pct for p in points]
        cells.append(
            RegimeCell(
                method=method,
                suite=suite,
                mu=mu,
                points=len(points),
                accuracy=fmean(p.accuracy for p in points),
                stability=fmean(p.stability for p in points),
                q_ov=fmean(p.q_ov for p in points),
                debris_pct=None if None in debris else fmean(cast('list[float]', debris)),
                k=fmean(p.k for p in points),
            )
        )
    return cells
