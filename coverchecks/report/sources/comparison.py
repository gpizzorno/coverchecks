"""Module for reading the method comparison on the planted suites."""

from __future__ import annotations

import functools
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from statistics import fmean, median
from typing import TYPE_CHECKING, Any, cast

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    BASELINE,
    CAP_SUITES,
    COMPARISON_SUITES,
    DETECTABLE_MU,
    MIXING_CHOICES,
    MULTIPLICITY_SUITES,
    PLANTED_FAMILIES,
    PRODUCERS,
    PROJECTION_SUITES,
    SCALE_SUITES,
    SPARSE_SUITES,
    MissingResultError,
    declared_mixing,
    generalisation,
    margin_over_baseline,
    method_scores,
    planted_graphs,
    run,
    setting_points,
    weighted_suite,
)
from coverchecks.report.sources.methods import COMPARISON_METHODS, dcsbm_grid, infomap_grid

if TYPE_CHECKING:
    from coverchecks.report.sources.core import (
        GeneralisationCell,
        PlantedGraph,
        Score,
        WeightedSuite,
    )

# directed suite -> projection pairs
PROJECTED_FROM: dict[str, str] = {'lfr-om2-undirected': 'lfr-om2'}
PRODUCERS.update(
    {
        'method_comparison_sparse_replicated.json': 'python scripts/compare_methods.py --suite lfr-sparse-replicated',
        'method_comparison_undirected.json': 'python scripts/compare_methods.py --suite lfr-om2-undirected',
        'method_comparison_om4_replicated.json': 'python scripts/compare_methods.py --suite lfr-om4-replicated',
        'method_comparison_om5_replicated.json': 'python scripts/compare_methods.py --suite lfr-om5-replicated',
        'method_comparison_replicated.json': 'python scripts/compare_methods.py --suite lfr-om2-replicated',
        'method_comparison_om3_replicated.json': 'python scripts/compare_methods.py --suite lfr-om3-replicated',
        'method_comparison_sbm_replicated.json': 'python scripts/compare_methods.py --suite sbm-replicated',
        'method_comparison_lfr10k_replicated.json': 'python scripts/compare_methods.py --suite lfr10k-replicated',
        'method_comparison_lfr50k_replicated.json': 'python scripts/compare_methods.py --suite lfr50k-replicated',
        'method_comparison_realdata.json': 'python scripts/compare_methods.py --suite lfr-om2-realdata',
    }
)
# the step size used to determine if an edge limits a method
EDGE_STEP = 0.01
# mixing range for the wiki-topcats subsamples
BAND = (0.3, 0.65)
SUBSETS: tuple[tuple[str, Any], ...] = (
    ('all graphs', lambda _: True),
    (
        f'band \\(\\mu \\in [{BAND[0]}, {BAND[1]}]\\)',
        lambda s: BAND[0] <= s.mixing <= BAND[1],
    ),
    (f'\\(\\mu \\le {DETECTABLE_MU}\\)', lambda s: s.mixing <= DETECTABLE_MU),
    (
        f'\\(\\mu \\le {DETECTABLE_MU}\\), overlapping',
        lambda s: s.mixing <= DETECTABLE_MU and s.planted_overlap > 0,
    ),
)
# further scope for the per-realization spread
OVERLAPPING = ('planted overlap', lambda s: s.planted_overlap > 0)
COMPARISON_SCOPES: tuple[tuple[str, Any], ...] = (
    ('all', lambda _s: True),
    ('overlapping', lambda s: s.planted_overlap > 0),
    ('zero-overlap', lambda s: s.planted_overlap == 0),
    ('detectable', lambda s: s.mixing <= DETECTABLE_MU),
    ('beyond', lambda s: s.mixing > DETECTABLE_MU),
    ('band', lambda s: BAND[0] <= s.mixing <= BAND[1]),
    ('overlapping, detectable', lambda s: s.planted_overlap > 0 and s.mixing <= DETECTABLE_MU),
    ('overlapping, beyond', lambda s: s.planted_overlap > 0 and s.mixing > DETECTABLE_MU),
)
_COUNT_WORDS = ('no', 'one', 'two', 'three', 'four', 'five', 'six')
# mixing value at which Xie, Kelley, and Szymanski (2013) ranked their methods
SURVEY_MIXING = 0.3
# survey's overlap levels, in percent of nodes
SURVEY_OVERLAPS: tuple[float, ...] = (10.0, 50.0)
# the four methods also run by the survey
SURVEY_SHARED: tuple[str, ...] = ('OSLOM', 'SLPA', 'CPMd', 'link communities')
SURVEY_INDICES: tuple[tuple[str, str], ...] = (('omega', 'omega'), ('onmi', 'own'))


def suite_graphs(suite: str) -> list[PlantedGraph]:
    """Return the planted graphs scored in a comparison file."""
    index = planted_graphs()
    return [index[stem] for stem in sorted({score.stem for score in method_scores(suite, methods=(BASELINE,))})]


def arcs_per_node(suite: str) -> tuple[float, float]:
    """Return the fewest and the most arcs per node over a planted suite's graphs, in every realization."""
    values = [graph.n_edges / graph.n_nodes for graph in suite_graphs(suite)]
    return min(values), max(values)


def realised_mixing(suite: str, mu: float) -> tuple[float, float]:
    """Return the lowest and highest realized mixing over a suite's graphs at one requested value."""
    values = [graph.realised_mu for graph in suite_graphs(suite) if graph.requested_mu == mu]
    return min(values), max(values)


def limiting_edges(suite: str) -> dict[str, dict[str, dict[str, tuple[str, float]]]]:
    """Return, by method and graph, each parameter with its selected value at an edge that limited the method."""
    found: dict[str, dict[str, dict[str, tuple[str, float]]]] = defaultdict(dict)
    for row in run({**COMPARISON_SUITES, **CAP_SUITES, **SPARSE_SUITES, **SCALE_SUITES}[suite])['rows']:
        edges = {
            parameter: (edge['edge'], float(edge['gain']))
            for parameter, edge in (row.get('grid_edges') or {}).items()
            if float(edge['gain']) > EDGE_STEP
        }
        if edges:
            found[row['method']][row['stem']] = edges
    return dict(found)


def at_no_edge(suite: str, *methods: str) -> set[str]:
    """Return the graphs of a suite on which none of `methods` selected a setting at any edge of its grid."""
    rows = run({**COMPARISON_SUITES, **CAP_SUITES, **SPARSE_SUITES, **SCALE_SUITES}[suite])['rows']
    at_edge = {row['stem'] for row in rows if row['method'] in methods and row.get('grid_edges')}
    return {row['stem'] for row in rows} - at_edge


def realisation_of(stem: str) -> int:
    """Return the realization of a planted stem, or 0 for an unprefixed stem."""
    match = re.match(r'r(\d\d)_', stem)
    return int(match.group(1)) if match else 0


def realisation_margins(method: str = 'OSLOM', suite: str = 'lfr-om2', scope: str = 'all graphs') -> dict[int, float]:
    """Return a method's mean paired margin over the baseline on one scope, realization by realization.

    Arguments:
        method: the method to difference against :data:`BASELINE`.
        suite: a key of :data:`COMPARISON_SUITES`.
        scope: a name in :data:`SUBSETS`, or 'planted overlap'.

    Returns:
        Realization -> mean margin over that realization's graphs in the scope.

    """
    keep = dict((*SUBSETS, OVERLAPPING))[scope]
    by_realisation: dict[int, list[float]] = defaultdict(list)
    for margin in margin_over_baseline(method_scores(suite, methods=(method, BASELINE)), method):
        if keep(margin):
            by_realisation[realisation_of(margin.stem)].append(margin.gt_omega)
    return {realisation: fmean(values) for realisation, values in sorted(by_realisation.items())}


@dataclass(frozen=True)
class Comparison:
    """One method against the baseline on one subset of the planted suite."""

    method: str
    subset: str
    # graphs in the subset, every one of them paired
    graphs: int
    score: float
    baseline: float
    margin: float
    # graphs won by the method, out of those not scored identically by the two
    wins: int
    compared: int
    p_value: float


def compare_subsets(  # noqa: PLR0913
    method: str,
    *,
    index: str = 'omega',
    selection: str = 'omega',
    suite: str = 'lfr-om2',
    protocol: str = 'oracle',
    against: str = BASELINE,
    subsets: Sequence[tuple[str, Callable[[Score], bool]]] = SUBSETS,
) -> list[Comparison]:
    r"""Score a method against :data:`BASELINE` on each of :data:`SUBSETS`, or on each of the `subsets` given.

    The comparison is paired on the graph and tested with the Wilcoxon signed-rank test.

    Arguments:
        method: the method to difference against the baseline.
        index: one of :data:`ACCURACY_INDICES`.
        selection: read `index` at the setting selected by Omega, or at its own best.
        suite: a key of :data:`COMPARISON_SUITES`.
        protocol: one of :data:`SELECTION_PROTOCOLS`.
        against: the method differenced against, :data:`BASELINE` unless two overlapping methods are compared.
        subsets: (name, predicate) pairs to read the comparison over.

    Returns:
        One :class:`Comparison` per subset, in the order given.

    Raises:
        ValueError: if a graph in a subset carries no score for `method`.

    """
    from scipy.stats import wilcoxon  # noqa: PLC0415

    scores = method_scores(suite, methods=(method, against))
    baseline = {s.stem: s.accuracy(index, selection, protocol) for s in scores if s.method == against}
    mine = {s.stem: s for s in scores if s.method == method}
    rows = []
    for name, keep in subsets:
        stems = sorted(s.stem for s in scores if s.method == against and keep(s))
        missing = [stem for stem in stems if stem not in mine]
        if missing:
            msg = f'{method} has no score on {len(missing)} graph(s) of subset {name!r}'
            raise ValueError(msg)
        ours = [mine[stem].accuracy(index, selection, protocol) for stem in stems]
        theirs = [baseline[stem] for stem in stems]
        deltas = [a - b for a, b in zip(ours, theirs, strict=True)]
        untied = [d for d in deltas if d != 0]
        rows.append(
            Comparison(
                method=method,
                subset=name,
                graphs=len(stems),
                score=sum(ours) / len(ours),
                baseline=sum(theirs) / len(theirs),
                margin=sum(deltas) / len(deltas),
                wins=sum(1 for d in untied if d > 0),
                compared=len(untied),
                p_value=float(wilcoxon(ours, theirs).pvalue),
            ),
        )
    return rows


def parameter_set_differences(
    method: str,
    subset: str = SUBSETS[-1][0],
    *,
    suite: str = 'lfr-om2',
    protocol: str = 'oracle',
    against: str = BASELINE,
) -> dict[tuple[float, float], list[float]]:
    """Return a method's paired Omega differences from `against` on one subset, by parameter set.

    A parameter set is a requested mixing parameter and a planted-overlap level, and its graphs are its realizations.
    The differences are those averaged by :func:`compare_subsets`, in the same order of graphs.
    """
    keep = dict(SUBSETS)[subset]
    scores = method_scores(suite, methods=(method, against))
    theirs = {s.stem: s for s in scores if s.method == against}
    ours = {s.stem: s for s in scores if s.method == method}
    points: dict[tuple[float, float], list[float]] = defaultdict(list)
    for stem in sorted(theirs):
        base = theirs[stem]
        if keep(base):
            points[round(base.mu, 6), round(base.planted_overlap, 6)].append(
                ours[stem].accuracy(protocol=protocol) - base.accuracy(protocol=protocol)
            )
    return dict(points)


def points_positive(differences: dict[tuple[float, float], list[float]]) -> tuple[int, int]:
    """Count the parameter sets with a positive mean difference over their realizations."""
    return sum(fmean(values) > 0 for values in differences.values()), len(differences)


def compare_by_mu(method: str, suite: str = 'lfr-om2') -> dict[float, Comparison]:
    """Score a method against :data:`BASELINE` at each requested mixing parameter, paired on the graph.

    Arguments:
        method: the method to difference against the baseline.
        suite: a key of :data:`COMPARISON_SUITES`.

    Returns:
        Requested mixing parameter -> the comparison over that parameter's graphs.

    """
    mus = sorted({s.mu for s in method_scores(suite, methods=(method, BASELINE))})
    by_mu = tuple((f'mu = {mu:g}', lambda s, mu=mu: s.mu == mu) for mu in mus)
    return dict(zip(mus, compare_subsets(method, suite=suite, subsets=by_mu), strict=True))


@dataclass(frozen=True)
class GridEdge:
    """The frequency with which a method selects one end of one parameter's grid, and the last step's gain there."""

    method: str
    parameter: str
    edge: str
    graphs: int
    # the number of graphs in the suite
    of: int
    # the best score at the edge less the best one step inward
    median_gain: float
    max_gain: float
    # the requested mixing of each graph that selects the edge
    mu: tuple[float, ...]


def grid_edges(suite: str) -> list[GridEdge]:
    """Return every (method, parameter, edge) holding the matched protocol's selection on some graph."""
    rows = run({**COMPARISON_SUITES, **CAP_SUITES, **SPARSE_SUITES, **SCALE_SUITES}[suite])['rows']
    found: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        for parameter, edge in (row.get('grid_edges') or {}).items():
            found[(row['method'], parameter, edge['edge'])].append((float(edge['gain']), float(row['mu'])))
    graphs = len({row['stem'] for row in rows})
    return [
        GridEdge(
            method,
            parameter,
            edge,
            len(cells),
            graphs,
            median(g for g, _ in cells),
            max(g for g, _ in cells),
            tuple(mu for _, mu in cells),
        )
        for (method, parameter, edge), cells in sorted(found.items())
    ]


def methods_ranked(
    subset: str,
    *,
    index: str = 'omega',
    selection: str = 'omega',
    suite: str = 'lfr-om2',
    methods: Collection[str] | None = None,
) -> list[Comparison]:
    """Return every method but the baseline on a subset, from the best.

    Arguments:
        subset: a name from :data:`SUBSETS`.
        index: the accuracy index, in the form taken by :func:`compare_subsets`.
        selection: the setting for reading that index, in the form taken by :func:`compare_subsets`.
        suite: a key of :data:`COMPARISON_SUITES`.
        methods: the methods to rank, in the form taken by :func:`method_scores`.

    Returns:
        One :class:`Comparison` per method, descending by score.

    Raises:
        ValueError: if `subset` is not one of :data:`SUBSETS`.

    """
    names = [name for name, _ in SUBSETS]
    if subset not in names:
        msg = f'unknown subset {subset!r}. Choose from {", ".join(names)}'
        raise ValueError(msg)
    ranked = sorted({s.method for s in method_scores(suite, methods=methods)} - {BASELINE})
    rows = [
        row
        for method in ranked
        for row in compare_subsets(method, index=index, selection=selection, suite=suite)
        if row.subset == subset
    ]
    return sorted(rows, key=lambda r: r.score, reverse=True)


@dataclass(frozen=True)
class ProjectionPair:
    """A method on the directed graphs of a subset and on their undirected projection, paired on the graph."""

    method: str
    subset: str
    protocol: str
    graphs: int
    directed: float
    undirected: float
    # the mean paired difference, undirected minus directed
    difference: float
    # graphs scored higher on the projection, out of those not scored identically by the two
    higher: int
    compared: int
    p_value: float


def projection_pairs(
    subset: str = SUBSETS[-1][0], protocol: str = 'oracle', *, suite: str = 'lfr-om2-undirected'
) -> list[ProjectionPair]:
    """Return every method's Omega on the directed graphs against their undirected projection.

    The pairs are matched on the stem and tested with the Wilcoxon signed-rank test, and the subset is decided on the
    directed suite's scores.

    Arguments:
        subset: a name in :data:`SUBSETS`.
        protocol: one of :data:`SELECTION_PROTOCOLS`.
        suite: a key of :data:`PROJECTION_SUITES`.

    Returns:
        One :class:`ProjectionPair` per method run on the projection, in :data:`COMPARISON_METHODS` order.

    Raises:
        ValueError: if the two files do not hold the same graphs for a method.

    """
    from scipy.stats import wilcoxon  # noqa: PLC0415

    keep = dict(SUBSETS)[subset]
    undirected = method_scores(suite, methods=COMPARISON_METHODS)
    methods = [method for method in COMPARISON_METHODS if any(s.method == method for s in undirected)]
    directed = method_scores(PROJECTED_FROM[suite], methods=methods)
    rows = []
    for method in methods:
        before = {s.stem: s for s in directed if s.method == method}
        after = {s.stem: s for s in undirected if s.method == method}
        if set(before) != set(after):
            msg = f'{method}: the projection holds {len(after)} graphs and the directed suite {len(before)}'
            raise ValueError(msg)
        stems = sorted(stem for stem, score in before.items() if keep(score))
        ours = [after[stem].accuracy(protocol=protocol) for stem in stems]
        theirs = [before[stem].accuracy(protocol=protocol) for stem in stems]
        deltas = [a - b for a, b in zip(ours, theirs, strict=True)]
        untied = [d for d in deltas if d != 0]
        rows.append(
            ProjectionPair(
                method=method,
                subset=subset,
                protocol=protocol,
                graphs=len(stems),
                directed=fmean(theirs),
                undirected=fmean(ours),
                difference=fmean(deltas),
                higher=sum(1 for d in untied if d > 0),
                compared=len(untied),
                p_value=float(wilcoxon(ours, theirs).pvalue) if untied else math.nan,
            )
        )
    return rows


def comparison_grid(suite: str) -> dict[str, int]:
    """Return the number of settings held by each method's grid on a planted suite.

    Raises:
        ValueError: if a method's grid differs between graphs.

    """
    sizes: dict[str, set[int]] = defaultdict(set)
    for row in run({**COMPARISON_SUITES, **CAP_SUITES, **SPARSE_SUITES, **SCALE_SUITES, **PROJECTION_SUITES}[suite])[
        'rows'
    ]:
        sizes[row['method']].add(int(row['settings']))
    uneven = sorted(method for method, values in sizes.items() if len(values) != 1)
    if uneven:
        msg = f'{suite}: the grids of {", ".join(uneven)} differ between graphs'
        raise ValueError(msg)
    return {method: next(iter(values)) for method, values in sizes.items()}


@dataclass(frozen=True)
class CodaGrid:
    """CoDA's grid on every planted graph, with community counts relative to graph size and the fixed count."""

    divisors: tuple[float, ...]
    fixed_k: int
    seeds: int
    sweeps: int


def coda_grid() -> CodaGrid:
    """Read CoDA's grid from every `pcoda_` sweep's manifest, and refuse a sweep differing in grid or seed count.

    Raises:
        MissingResultError: if no sweep has been pulled.
        ValueError: if two sweeps ran different grids.

    """
    paths = sorted(core.RUNS.glob('pcoda_coda_*/manifest.json'))
    if not paths:
        msg = f'no CoDA sweeps under {core.RUNS}/pcoda_coda_*. Collect them with coverchecks.cluster'
        raise MissingResultError(msg)
    grids = set()
    for path in paths:
        manifest = json.loads(path.read_text())
        if set(manifest['grid']) != {'k_arm'}:
            msg = f'{path.parent.name} sweeps {sorted(manifest["grid"])}, not the number of communities alone'
            raise ValueError(msg)
        arms = manifest['grid']['k_arm']
        grids.add(
            (
                tuple(sorted(float(arm['divisor']) for arm in arms if arm['k_rule'] == 'relative')),
                tuple(int(arm['k']) for arm in arms if arm['k_rule'] == 'fixed'),
                int(manifest['n_seeds']),
            )
        )
    if len(grids) != 1:
        msg = f'the CoDA sweeps ran {len(grids)} different grids'
        raise ValueError(msg)
    [(divisors, (fixed_k,), seeds)] = grids
    return CodaGrid(divisors=divisors, fixed_k=fixed_k, seeds=seeds, sweeps=len(paths))


@dataclass(frozen=True)
class MethodGrid:
    """A method's grid on a planted suite, with its varied parameters, settings, seeds, and documented default."""

    method: str
    # each parameter that takes more than one value
    parameters: tuple[tuple[str, tuple[Any, ...]], ...]
    settings: int
    seeds: int
    # the documented default setting, or None where the method's own criterion chooses
    default: tuple[tuple[str, Any], ...] | None


def method_grids(suite: str = 'lfr-om2') -> dict[str, MethodGrid]:
    """Return every method's grid on a planted suite.

    The values of CoDA, Infomap, and the DC-SBM are read from their sweeps' manifests.

    Raises:
        ValueError: if a method's grid or seed count differs between the suite's graphs.

    """
    settings = comparison_grid(suite)
    runs: dict[str, set[int]] = defaultdict(set)
    defaults: dict[str, set[tuple[tuple[str, Any], ...]]] = defaultdict(set)
    for row in run({**COMPARISON_SUITES, **CAP_SUITES, **SPARSE_SUITES}[suite])['rows']:
        runs[row['method']].add(int(row['runs']))
        defaults[row['method']].add(tuple(sorted((row.get('default_setting') or {}).items())))
    values: dict[str, dict[str, set[Any]]] = defaultdict(lambda: defaultdict(set))
    for point in setting_points(suite):
        for name, value in point.setting:
            values[point.method][name].add(value)
    coda, infomap, dcsbm = coda_grid(), infomap_grid(), dcsbm_grid()
    values['CoDA'] = {'divisor': set(coda.divisors), 'k': {coda.fixed_k}}
    values['Infomap'] = {'markov_time': set(infomap.markov_times), 'num_trials': set(infomap.trials)}
    values['DC-SBM'] = {'model': set(dcsbm.models)}
    grids = {}
    for method, count in settings.items():
        if len(runs[method]) != 1 or next(iter(runs[method])) % count:
            msg = f'{suite}: the runs of {method} are not a whole number of seeds per setting on every graph'
            raise ValueError(msg)
        default = next(iter(defaults[method])) if len(defaults[method]) == 1 else None
        varied = tuple(
            (name, tuple(sorted(levels, key=lambda v: (isinstance(v, str), v))))
            for name, levels in sorted(values[method].items())
            if len(levels) > 1 or method == 'CoDA'
        )
        grids[method] = MethodGrid(
            method=method,
            parameters=varied,
            settings=count,
            seeds=next(iter(runs[method])) // count,
            default=default or None,
        )
    return grids


@dataclass(frozen=True)
class ScopedMargin:
    """A method against the partition baseline on one scope of one planted family, and the firmness of its sign."""

    suite: str
    method: str
    scope: str
    graphs: int
    score: float
    baseline: float
    # the mean of the paired per-graph differences
    margin: float
    wins: int
    losses: int
    # the smallest and largest margin with each graph left out in turn
    loo_low: float
    loo_high: float
    # the graphs that change the margin's sign when removed alone
    pivots: tuple[str, ...]

    @property
    def sign_stable(self) -> bool:
        """Return whether the margin's sign is stable."""
        return not self.pivots


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def scoped_margins(suite: str = 'lfr-om2') -> list[ScopedMargin]:
    """Return every method's paired margin over :data:`BASELINE` on every scope of :data:`COMPARISON_SCOPES`.

    Arguments:
        suite: a key of :data:`COMPARISON_SUITES`.

    Returns:
        One row per (method, scope), methods in name order, scopes in declared order.

    Raises:
        ValueError: if a method lacks a graph scored for the baseline.

    """
    scores = method_scores(suite)
    baseline = {s.stem: s for s in scores if s.method == BASELINE}
    rows = []
    for method in sorted({s.method for s in scores} - {BASELINE}):
        mine = {s.stem: s for s in scores if s.method == method}
        for scope, keep in COMPARISON_SCOPES:
            stems = sorted(stem for stem, s in baseline.items() if keep(s))
            if not stems:
                continue
            missing = [stem for stem in stems if stem not in mine]
            if missing:
                msg = f'{method} has no {suite} score on {len(missing)} graph(s) of scope {scope!r}'
                raise ValueError(msg)
            deltas = [mine[stem].gt_omega - baseline[stem].gt_omega for stem in stems]
            margin = fmean(deltas)
            left_out = [(sum(deltas) - d) / (len(deltas) - 1) for d in deltas] if len(deltas) > 1 else [margin]
            rows.append(
                ScopedMargin(
                    suite=suite,
                    method=method,
                    scope=scope,
                    graphs=len(stems),
                    score=fmean(mine[stem].gt_omega for stem in stems),
                    baseline=fmean(baseline[stem].gt_omega for stem in stems),
                    margin=margin,
                    wins=sum(1 for d in deltas if d > 0),
                    losses=sum(1 for d in deltas if d < 0),
                    loo_low=min(left_out),
                    loo_high=max(left_out),
                    pivots=tuple(
                        stem for stem, value in zip(stems, left_out, strict=True) if _sign(value) != _sign(margin)
                    ),
                )
            )
    return rows


def below_partitioner_count(suite: str = 'lfr-om2', scope: str = 'overlapping') -> str:
    """Return, in words, the number of methods with a negative margin on a scope."""
    rows = [r for r in scoped_margins(suite) if r.scope == scope]
    if not rows:
        msg = f'unknown scope {scope!r}. Choose from {", ".join(name for name, _ in COMPARISON_SCOPES)}'
        raise ValueError(msg)
    fragile = [r.method for r in rows if not r.sign_stable]
    if fragile:
        msg = f'on {suite} {scope!r} the sign of {", ".join(fragile)} turns on one graph'
        raise ValueError(msg)
    below, total = sum(1 for r in rows if r.margin < 0), len(rows)
    if below == total:
        return f'all {_COUNT_WORDS[total]}'
    return f'{_COUNT_WORDS[below]} of the {_COUNT_WORDS[total]}'


@dataclass(frozen=True)
class RealisedRange:
    """The realized mixing at a requested value of a planted family."""

    family: str
    requested_mu: float
    graphs: int
    low: float
    high: float
    all_graphs: int
    all_low: float
    all_high: float


def realised_ranges(family: str = 'lfr-om2') -> list[RealisedRange]:
    """Return the realized mixing range at each requested value.

    Raises:
        KeyError: if `family` names no registered family.
        MissingResultError: if the planted index has not been written.

    """
    from fnmatch import fnmatch  # noqa: PLC0415

    base, replicates = PLANTED_FAMILIES[family]
    graphs = [g for g in planted_graphs().values() if g.index == base or fnmatch(g.index, replicates)]
    rows = []
    for mu in sorted({g.requested_mu for g in graphs}):
        cell = [g for g in graphs if g.requested_mu == mu]
        published = [g.realised_mu for g in cell if g.index == base]
        everything = [g.realised_mu for g in cell]
        rows.append(
            RealisedRange(
                family=family,
                requested_mu=mu,
                graphs=len(published),
                low=min(published),
                high=max(published),
                all_graphs=len(everything),
                all_low=min(everything),
                all_high=max(everything),
            )
        )
    return rows


@dataclass(frozen=True)
class MixingEffect:
    """A published comparison computed under each declared mixing parameter."""

    result: str
    subset: str
    method: str
    graphs: tuple[int, int]
    margin: tuple[float, float]
    wins: tuple[str, str]
    p: tuple[float, float] | None

    @property
    def changes(self) -> tuple[str, ...]:
        """Return the differences between the two readings, amongst membership, the sign, and significance at 0.05."""
        found = []
        if self.graphs[0] != self.graphs[1]:
            found.append('graphs')
        if (self.margin[0] > 0) != (self.margin[1] > 0):
            found.append('sign')
        if self.p is not None and (self.p[0] < 0.05) != (self.p[1] < 0.05):  # noqa: PLR2004
            found.append('significance')
        return tuple(found)


def mixing_effects() -> list[MixingEffect]:
    """Recompute every published subset comparison under both mixing parameters."""

    def read() -> tuple[dict[tuple[str, str], Comparison], list[GeneralisationCell], list[WeightedSuite]]:
        methods = sorted({s.method for s in method_scores()} - {BASELINE})
        subsets = {(c.method, c.subset): c for m in methods for c in compare_subsets(m)}
        return subsets, generalisation(), weighted_suite()

    readings = {}
    for choice in MIXING_CHOICES:
        with declared_mixing(choice):
            readings[choice] = read()
    (req_sub, req_gen, req_w), (rea_sub, rea_gen, rea_w) = readings['requested'], readings['realised']

    effects = [
        MixingEffect(
            result='tab:methods',
            subset=subset,
            method=method,
            graphs=(req_sub[method, subset].graphs, rea_sub[method, subset].graphs),
            margin=(req_sub[method, subset].margin, rea_sub[method, subset].margin),
            wins=cast(
                'tuple[str, str]',
                tuple(f'{c.wins}/{c.compared}' for c in (req_sub[method, subset], rea_sub[method, subset])),
            ),
            p=(req_sub[method, subset].p_value, rea_sub[method, subset].p_value),
        )
        for method, subset in req_sub
    ]
    realised_gen = {(c.suite, c.planted_overlap): c for c in rea_gen}
    for cell in req_gen:
        other = realised_gen[cell.suite, cell.planted_overlap]
        effects.append(
            MixingEffect(
                result='tab:partition-ceiling',
                subset=f'{cell.suite}, {cell.planted_overlap:.0f}% overlap',
                method='OSLOM',
                graphs=(cell.graphs, other.graphs),
                margin=(cell.margin, other.margin),
                wins=(f'{cell.wins}/{cell.graphs}', f'{other.wins}/{other.graphs}'),
                p=None,
            )
        )
    realised_w = {r.arm: r for r in rea_w}
    for row in req_w:
        other = realised_w[row.arm]
        effects.append(
            MixingEffect(
                result='tab:weight-arms',
                subset=f'overlap, mu <= {DETECTABLE_MU}',
                method=row.arm,
                graphs=(row.subset_graphs, other.subset_graphs),
                margin=(row.subset, other.subset),
                wins=('', ''),
                p=None,
            )
        )
    return effects


@dataclass(frozen=True)
class SurveyCell:
    """Every method's mean score at one of the survey's parameter sets, on one suite under one index."""

    suite: str
    directed: bool
    overlap: float
    index: str
    graphs: int
    means: dict[str, float]


@functools.cache
def survey_design_cells() -> tuple[SurveyCell, ...]:
    """Read :data:`COMPARISON_METHODS` at the survey's mixing value and overlap levels, on every planted suite.

    The suites are the four membership caps of the directed LFR suite, the sparse suite, and the undirected
    projection. Each entry is a mean over its realizations.
    """
    cells = []
    for suite in (*MULTIPLICITY_SUITES.values(), *SPARSE_SUITES, *PROJECTION_SUITES):
        scores = method_scores(suite, methods=COMPARISON_METHODS)
        for overlap in SURVEY_OVERLAPS:
            chosen = [
                s for s in scores if math.isclose(s.mu, SURVEY_MIXING) and math.isclose(s.planted_overlap, overlap)
            ]
            for index, selection in SURVEY_INDICES:
                by_method: dict[str, list[float]] = defaultdict(list)
                for score in chosen:
                    by_method[score.method].append(score.accuracy(index, selection))
                [graphs] = {len(values) for values in by_method.values()}
                cells.append(
                    SurveyCell(
                        suite=suite,
                        directed=suite not in PROJECTION_SUITES,
                        overlap=overlap,
                        index=index,
                        graphs=graphs,
                        means={m: fmean(values) for m, values in by_method.items()},
                    )
                )
    return tuple(cells)
