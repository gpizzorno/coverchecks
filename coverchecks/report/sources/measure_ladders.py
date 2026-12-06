"""Module for reading the quality measures' ladders, the ring of cliques, and the granularity sweep."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from coverchecks.report.sources.core import PRODUCERS, MissingResultError, run
from coverchecks.report.sources.corpus import _median, _median_exact

# the four quality measures under test
MEASURES = ('Q_ov', 'Q_dwo', 'DQ', 'LQ')
# validation ladders of every family
LADDER_FAMILIES: dict[str, tuple[str, ...]] = {
    'lfr': ('c9/qv_lfr_index.json', *(f'c9/qv_lfr_r{r:02d}_index.json' for r in range(1, 10))),
    'sbm': ('c9/qv_sbm_sbm_index.json', *(f'c9/qv_sbm_r{r:02d}_sbm_index.json' for r in range(1, 10))),
    'dblp': ('c9/qv_dblp_k60.json', 'c9/qv_dblp_k60x10.json'),
    'dblp-partition': ('c9/qv_dblp_k60_partition.json', 'c9/qv_dblp_k60x10_partition.json'),
}
LADDER_FAMILIES['lfr10k'] = ('c14/qv_lfr10k_index.json', *(f'c14/qv_r{r:02d}_lfr10k_index.json' for r in range(1, 5)))
LADDER_FAMILIES['lfr50k'] = ('c14/qv_lfr50k_index.json', *(f'c14/qv_r{r:02d}_lfr50k_index.json' for r in range(1, 3)))
# the subsets of a family's graphs the failure is reported on
LADDER_SUBSETS = ('partition', 'overlapping', 'all')
REFERENCE_LFR_LADDERS = 'reference_lfr_ladders.json'
PRODUCERS[REFERENCE_LFR_LADDERS] = 'python scripts/eval_reference_lfr_ladders.py'
LADDER_SCALE_FAMILIES = ('lfr', 'lfr10k', 'lfr50k')
GRANULARITY_SWEEPS: dict[str, str] = {
    'published': 'dblp_granularity.json',
    'venues': 'c9/dblp_granularity_overlapping.json',
    'partition': 'c9/dblp_granularity_partition.json',
}
PRODUCERS[GRANULARITY_SWEEPS['venues']] = (
    'python scripts/sweep_dblp_granularity.py --reference overlapping --seeds-per-target 10 '
    '--subsample-dir data/dblp-granularity-x10d --skip-build --out runs/c9/dblp_granularity_overlapping.json'
)
PRODUCERS[GRANULARITY_SWEEPS['partition']] = (
    'python scripts/sweep_dblp_granularity.py --reference partition --seeds-per-target 10 '
    '--subsample-dir data/dblp-granularity-x10d --out runs/c9/dblp_granularity_partition.json'
)
PRODUCERS['c9/resolution_limit.json'] = 'python scripts/resolution_limit.py --out runs/c9/resolution_limit.json'
# the ladders of the published LFR suite and ten DBLP subsamples
EQ_LADDERS = 'eq_ladders.json'
PRODUCERS[EQ_LADDERS] = 'python scripts/eval_eq_ladders.py'
# the measures the EQ run scores
EQ_MEASURES = ('EQ', 'Q_ov', 'Q_dwo')
LOGISTIC_LADDERS = 'logistic_ladders.json'
PRODUCERS[LOGISTIC_LADDERS] = 'python scripts/eval_logistic_ladders.py'
# Lázár et al.'s measure through the same ladders
LAZAR_LADDERS = 'lazar_ladders.json'
PRODUCERS[LAZAR_LADDERS] = 'python scripts/eval_lazar_ladders.py'
PRODUCERS['wlfr_wecan.json'] = 'python scripts/eval_wecan.py --out runs/wlfr_wecan.json'
PRODUCERS['compute_total.json'] = 'python scripts/eval_compute_total.py'
QLR_ORACLE = 'qlr_oracle.json'
PRODUCERS[QLR_ORACLE] = 'python scripts/eval_qlr_oracle.py'
LINK_COMMUNITIES_REFERENCE = 'link_communities_reference.json'
PRODUCERS[LINK_COMMUNITIES_REFERENCE] = (
    'bash scripts/build_linkcomm_rlib.sh && python scripts/check_link_communities.py'
)
EQ_FAMILIES = ('lfr', 'dblp')
NOISE_TOLERANCE = 1e-12
NOISE_DRAWS = 'noise_draws.json'
PRODUCERS[NOISE_DRAWS] = 'python scripts/eval_noise_draws.py'
# Chen, Kuzmin, and Szymanski's overlapping modularity density through the ladders
QDS_LADDERS = 'qds_ladders.json'
PRODUCERS[QDS_LADDERS] = 'python scripts/eval_qds_ladders.py'
# the detectability boundary the Q_ds^ov mixing ranges split at, on requested mu
QDS_DETECTABLE_MU = 0.5
PUBLIC_Q_OV = 'public_q_ov.json'
PRODUCERS[PUBLIC_Q_OV] = 'python scripts/check_public_q_ov.py'
# the same check at the latest release of each library, graph-tool included
PUBLIC_Q_OV_LATEST = 'public_q_ov_latest.json'
PRODUCERS[PUBLIC_Q_OV_LATEST] = (
    'sh scripts/make_latest_env.sh && '
    '.venv-latest/bin/python scripts/check_public_q_ov.py --out runs/public_q_ov_latest.json'
)

# the arguments writing each ladder: an LFR or SBM ladder reads its suite's index, and a DBLP ladder a folder of
# subsamples, the five published or the ten distinct, with overlapping or partition references
_LADDER_ARGUMENTS: dict[str, str] = {
    'c9/qv_lfr_index.json': '--index index.json',
    **{f'c9/qv_lfr_r{r:02d}_index.json': f'--index r{r:02d}_index.json' for r in range(1, 10)},
    'c9/qv_sbm_sbm_index.json': '--family sbm --index sbm_index.json',
    **{f'c9/qv_sbm_r{r:02d}_sbm_index.json': f'--family sbm --index r{r:02d}_sbm_index.json' for r in range(1, 10)},
    'c9/qv_dblp_k60.json': '--family dblp --subsample-dir data/dblp-subsamples --expect 5',
    'c9/qv_dblp_k60x10.json': '--family dblp --subsample-dir data/dblp-k60x10d --expect 10',
    'c9/qv_dblp_k60_partition.json': '--family dblp --subsample-dir data/dblp-subsamples-partition --expect 5',
    'c9/qv_dblp_k60x10_partition.json': '--family dblp --subsample-dir data/dblp-k60x10d-partition --expect 10',
}
for _ladder_family in ('lfr', 'sbm', 'dblp', 'dblp-partition'):
    for _name in LADDER_FAMILIES[_ladder_family]:
        PRODUCERS[_name] = f'python scripts/validate_quality_measures.py {_LADDER_ARGUMENTS[_name]} --out runs/{_name}'

for _ladder_family in ('lfr10k', 'lfr50k'):
    for _name in LADDER_FAMILIES[_ladder_family]:
        PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_large_ladders.sh   (one job per realisation)'


@dataclass(frozen=True)
class Ladder:
    """A summary of a measure on one family of validation ladders."""

    measure: str
    graphs: int
    # the graphs on which the reference cover scores at least as well as every merged and every split cover
    peaks: int
    # the median over every graph of the best rival's score minus the reference's, negative where the reference wins
    median_score_gap: float
    # the median `k` of the highest-scoring cover on the merge ladder, and of the reference cover
    median_peak_k: int | float
    median_true_k: int | float
    # the largest score gap over the graphs, and the requested mixing parameter of the graph it fell on
    largest_score_gap: float = 0.0
    largest_score_gap_mu: float | None = None


def _beats_all(row: dict[str, Any], measure: str, ladder: str) -> bool:
    """Return whether the reference cover scores at least as well as every cover on this ladder."""
    return all(row['truth'][measure] >= rung[measure] for rung in row[ladder])


def _peaks_at_truth(row: dict[str, Any], measure: str) -> bool:
    """Return whether the reference cover is the maximum on both the merge and the split ladder."""
    return _beats_all(row, measure, 'merge') and _beats_all(row, measure, 'split')


def _median_float(values: list[float]) -> float:
    """Return the median of a float series, or 0.0 for an empty one.

    The two middle values of an even-length series are averaged, unrounded, unlike :func:`_median`.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def ladders(name: str, *, partitions_only: bool = False) -> list[Ladder]:
    """Summarize a validation run, one row per measure.

    Arguments:
        name: the result file, e.g. ``'quality_validation.json'``.
        partitions_only: keep only the zero-overlap graphs, the only ones on which DQ and LQ are well defined.

    Returns:
        One :class:`Ladder` per measure, in :data:`MEASURES` order.

    Raises:
        MissingResultError: if the run has not been produced.

    """
    rows = run(name)
    if partitions_only:
        rows = [row for row in rows if row.get('overlap_pct', 0.0) == 0.0]

    outcomes = []
    for measure in MEASURES:
        score_gaps, peak_ks = [], []
        for row in rows:
            score_gaps.append(_score_gap(row, measure))
            # the merge ladder alone
            candidates = [(row['truth'][measure], row['true_k'])]
            candidates += [(rung[measure], rung['k']) for rung in row['merge']]
            peak_ks.append(max(candidates)[1])
        outcomes.append(
            Ladder(
                measure=measure,
                graphs=len(rows),
                peaks=sum(_peaks_at_truth(row, measure) for row in rows),
                median_score_gap=_median_float(score_gaps),
                median_peak_k=_median_exact(peak_ks),
                median_true_k=_median_exact([row['true_k'] for row in rows]),
                largest_score_gap=max(score_gaps),
                largest_score_gap_mu=max(zip(score_gaps, rows, strict=True), key=lambda pair: pair[0])[1].get(
                    'requested_mu'
                ),
            ),
        )
    return outcomes


def granularity() -> list[tuple[int, int, float, dict[str, str]]]:
    """Summarize the granularity sweep, one row per target `k`.

    Returns:
        ``(target_k, mean_nodes, mean_null_ratio, {measure: 'peaks/graphs'})`` per granularity,
        ascending.

    Raises:
        MissingResultError: if the sweep has not been produced.

    """
    rows = run('dblp_granularity.json')
    by_target: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_target.setdefault(int(row['max_communities']), []).append(row)

    table = []
    for target in sorted(by_target):
        group = by_target[target]
        scores = {m: f'{sum(_peaks_at_truth(r, m) for r in group)}/{len(group)}' for m in MEASURES}
        table.append(
            (
                target,
                round(sum(r['n_nodes'] for r in group) / len(group)),
                sum(r['nulls']['null_ratio'] for r in group) / len(group),
                scores,
            ),
        )
    return table


def null_ratio_span() -> tuple[float, float]:
    """Return the smallest and largest damping ratio in the granularity sweep.

    Returns:
        ``(minimum, maximum)`` of ``nulls.null_ratio``.

    Raises:
        MissingResultError: if the sweep has not been produced.

    """
    ratios = [row['nulls']['null_ratio'] for row in run('dblp_granularity.json')]
    return min(ratios), max(ratios)


@dataclass(frozen=True)
class Ring:
    """A ring of cliques, scored against its own pairwise-merged cover."""

    n_cliques: int
    n_nodes: int
    # `merged - truth` per measure, positive where the measure prefers the coarser cover
    margin: dict[str, float]
    # True where the reference cover strictly outscores the merged one
    holds: dict[str, bool]
    # True where the merged cover strictly outscores the reference cover
    fails: dict[str, bool]


def resolution_limits() -> list[Ring]:
    """Return the ring-of-cliques sweep, ascending in ring size.

    Returns:
        One :class:`Ring` per size tested.

    Raises:
        MissingResultError: if the sweep has not been produced.

    """
    return [
        Ring(
            n_cliques=int(row['n_cliques']),
            n_nodes=int(row['n_nodes']),
            margin={m: float(row['margin'][m]) for m in MEASURES},
            holds={m: bool(row['holds'][m]) for m in MEASURES},
            fails={m: bool(row['fails'][m]) for m in MEASURES},
        )
        for row in sorted(run('resolution_limit.json'), key=lambda r: r['n_cliques'])
    ]


def first_failure(rings: list[Ring]) -> dict[str, int | None]:
    """Return the smallest ring at which each measure strictly prefers the merged cover.

    Arguments:
        rings: as returned by :func:`resolution_limits`.

    Returns:
        Measure -> ring size, or None where the measure holds throughout the sweep.

    """
    return {measure: next((ring.n_cliques for ring in rings if ring.fails[measure]), None) for measure in MEASURES}


@dataclass(frozen=True)
class FailureCell:
    """The distance of a measure's maximum from the planted cover, over the graphs at one mixing parameter."""

    family: str
    measure: str
    # None for a family with no mixing parameter (DBLP)
    requested_mu: float | None
    subset: str
    graphs: int
    # the graphs on which the planted cover scores at least as well as every rung of both ladders
    peaks: int
    true_k: int | float
    # the community count at the measure's maximum over the reference cover and the merge ladder, median then range
    preferred_k: int | float
    preferred_k_low: int
    preferred_k_high: int
    # the best rung minus the reference cover over both ladders, negative where the reference wins, median then range
    score_gap: float
    score_gap_low: float
    score_gap_high: float


def _ladder_rows(family: str, *, published_only: bool) -> list[dict[str, Any]]:
    """Return every ladder of a family, each graph once."""
    names = LADDER_FAMILIES[family][:1] if published_only else LADDER_FAMILIES[family]
    seen: dict[str, dict[str, Any]] = {}
    for name in names:
        for row in run(name):
            seen.setdefault(row['stem'], row)
    return list(seen.values())


def _score_gap(row: dict[str, Any], measure: str) -> float:
    return max(rung[measure] for rung in row['merge'] + row['split']) - row['truth'][measure]


def _preferred_k(row: dict[str, Any], measure: str) -> int:
    candidates = [(row['truth'][measure], row['true_k'])] + [(r[measure], r['k']) for r in row['merge']]
    return max(candidates)[1]


@dataclass(frozen=True)
class ReferenceLadders:
    """Q_ov on the ladders of the reference generator's graphs, beside the base graphs at the same parameter sets."""

    graphs: int
    # the graphs on which some merged or randomly split cover outscored the planted one
    failures: int
    # the median over the graphs of the best rival's score minus the planted cover's (`_score_gap`), and the suite's
    score_gap: float
    suite_score_gap: float
    # the median number of communities at the maximum over the planted cover and the merge ladder
    preferred_k: int | float
    # the planted covers' sizes on the reference graphs, smallest and largest
    planted_k: tuple[int, int]
    # the largest distance of a graph's realized mixing from the requested value
    mixing_error: float


def reference_lfr_ladders(measure: str = 'Q_ov') -> ReferenceLadders:
    """Summarize one measure on the reference generator's graphs, beside the base suite's.

    The two are compared by parameter set, never graph by graph, and must hold the same parameter sets.
    """
    rows = run(REFERENCE_LFR_LADDERS)['records']
    suite = run('quality_validation.json')
    if sorted(row['design_stem'] for row in rows) != sorted(row['stem'] for row in suite):
        msg = f'{REFERENCE_LFR_LADDERS} does not hold the design points of the base suite'
        raise ValueError(msg)
    score_gap = [_score_gap(row, measure) for row in rows]
    return ReferenceLadders(
        graphs=len(rows),
        failures=sum(value > 0 for value in score_gap),
        score_gap=_median_float(score_gap),
        suite_score_gap=_median_float([_score_gap(row, measure) for row in suite]),
        preferred_k=_median_exact([_preferred_k(row, measure) for row in rows]),
        planted_k=(min(row['true_k'] for row in rows), max(row['true_k'] for row in rows)),
        mixing_error=max(abs(row['realised']['realised_mu'] - row['requested_mu']) for row in rows),
    )


def failure_size(
    family: str = 'lfr', measure: str = 'Q_ov', subset: str = 'partition', *, published_only: bool = True
) -> list[FailureCell]:
    """Return where a measure peaks and by how much the best rival beats the reference cover, by mixing parameter.

    Arguments:
        family: a key of :data:`LADDER_FAMILIES`.
        measure: a measure the ladders score, e.g. ``'Q_ov'`` or ``'Q_dwo'``.
        subset: one of :data:`LADDER_SUBSETS`.
        published_only: read the published realization alone.

    Returns:
        One entry per requested mixing parameter, ascending, or a single entry for DBLP.

    """
    return _failure_cells(_ladder_rows(family, published_only=published_only), family, measure, subset)


def _failure_cells(rows: list[dict[str, Any]], family: str, measure: str, subset: str) -> list[FailureCell]:
    """Group ladder rows by requested mixing parameter and summarize one measure's failure in each."""
    if subset not in LADDER_SUBSETS:
        msg = f'unknown subset {subset!r}; choose from {", ".join(LADDER_SUBSETS)}'
        raise ValueError(msg)
    rows = [row for row in rows if subset == 'all' or (row['overlap_pct'] == 0) == (subset == 'partition')]
    cells: dict[float | None, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[row['requested_mu']].append(row)
    out = []
    for mu in sorted(cells, key=lambda m: -1.0 if m is None else m):
        group = cells[mu]
        score_gap = [_score_gap(row, measure) for row in group]
        preferred = [_preferred_k(row, measure) for row in group]
        out.append(
            FailureCell(
                family=family,
                measure=measure,
                requested_mu=mu,
                subset=subset,
                graphs=len(group),
                peaks=sum(1 for value in score_gap if value <= 0),
                true_k=_median_exact([row['true_k'] for row in group]),
                preferred_k=_median_exact(preferred),
                preferred_k_low=min(preferred),
                preferred_k_high=max(preferred),
                score_gap=_median_float(score_gap),
                score_gap_low=min(score_gap),
                score_gap_high=max(score_gap),
            )
        )
    return out


@dataclass(frozen=True)
class LadderScale:
    """The peak of Q_ov on a size of the LFR family, over every realization, and the damping of its null term."""

    family: str
    nodes: int
    graphs: int
    # the graphs on which the planted cover scores at least as well as every rung of the merge and split ladders
    peaks: int
    # the fewest and most communities at Q_ov's maximum, and the fewest and most planted
    preferred_k: tuple[int, int]
    planted_k: tuple[int, int]
    # Q_ov's damped null term as a share of Newman's at the planted cover on the partition graphs, least and most
    damping: tuple[float, float]
    # the median margin by which the best rival beats the planted cover, by requested mixing parameter, every graph
    score_gap: dict[float, float]


def ladder_scale() -> list[LadderScale]:
    """Return Q_ov's behaviour at the planted cover on the LFR family at 1,000, 10,000, and 50,000 nodes."""
    found = []
    for family in LADDER_SCALE_FAMILIES:
        rows = _ladder_rows(family, published_only=False)
        cells = _failure_cells(rows, family, 'Q_ov', 'all')
        partitions = [row['nulls']['null_ratio'] for row in rows if row['truth_is_partition']]
        found.append(
            LadderScale(
                family=family,
                nodes=_median([int(row['n_nodes']) for row in rows]),
                graphs=len(rows),
                peaks=sum(cell.peaks for cell in cells),
                preferred_k=(min(c.preferred_k_low for c in cells), max(c.preferred_k_high for c in cells)),
                planted_k=(min(int(row['true_k']) for row in rows), max(int(row['true_k']) for row in rows)),
                damping=(min(partitions), max(partitions)),
                score_gap={float(cell.requested_mu): cell.score_gap for cell in cells},  # ty: ignore[invalid-argument-type]
            )
        )
    return found


@dataclass(frozen=True)
class GranularityCell:
    """The distance of each measure's maximum from the reference at a target granularity of one sweep."""

    sweep: str
    target_k: int
    graphs: int
    # the median ratio of Nicosia's null term to Newman's at the reference cover
    null_ratio: float
    # by measure, the graphs on which the reference scores at least as well as every rung of both ladders
    peaks: dict[str, int]
    # by measure, the median of the best rival minus the reference (negative where the reference wins)
    score_gap: dict[str, float]
    q_ov_score_gap_low: float
    q_ov_score_gap_high: float
    # the median community count at Q_ov's maximum over the reference and the merge ladder
    q_ov_preferred_k: int | float


def granularity_cells(sweep: str = 'venues') -> list[GranularityCell]:
    """Summarize one granularity sweep by target, ascending.

    Arguments:
        sweep: a key of :data:`GRANULARITY_SWEEPS`.

    """
    if sweep not in GRANULARITY_SWEEPS:
        msg = f'unknown sweep {sweep!r}; choose from {", ".join(GRANULARITY_SWEEPS)}'
        raise ValueError(msg)
    by_target: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in run(GRANULARITY_SWEEPS[sweep]):
        by_target[int(row['max_communities'])].append(row)
    cells = []
    for target in sorted(by_target):
        group = by_target[target]
        q_ov = [_score_gap(row, 'Q_ov') for row in group]
        cells.append(
            GranularityCell(
                sweep=sweep,
                target_k=target,
                graphs=len(group),
                null_ratio=_median_float([row['nulls']['null_ratio'] for row in group]),
                peaks={m: sum(_peaks_at_truth(row, m) for row in group) for m in MEASURES},
                score_gap={m: _median_float([_score_gap(row, m) for row in group]) for m in MEASURES},
                q_ov_score_gap_low=min(q_ov),
                q_ov_score_gap_high=max(q_ov),
                q_ov_preferred_k=_median_exact([_preferred_k(row, 'Q_ov') for row in group]),
            )
        )
    return cells


@dataclass(frozen=True)
class CpmWindows:
    """The number of a family's graphs on which some resolution puts the planted cover above every rival."""

    family: str
    graphs: int
    # the graphs on which some resolution puts the reference cover at or above every merge and random-split rung
    against_random_split: int
    # the same, with the structural split in place of the random one
    against_structural_split: int


def _window_open(window: Any) -> bool:
    """Return whether a CPM window ``[low, high]`` is non-empty (``low <= high``), where None is an open upper end."""
    return window is not None and window[0] is not None and (window[1] is None or window[0] <= window[1])


def cpm_windows(family: str = 'lfr', *, published_only: bool = False, partitions_only: bool = False) -> CpmWindows:
    """Count a ladder family's graphs on which some CPM resolution puts the reference cover at or above every rung."""
    rows = _ladder_rows(family, published_only=published_only)
    if partitions_only:
        # the constant Potts model is a partition measure, reported where it is defined
        rows = [row for row in rows if row['overlap_pct'] == 0]
    return CpmWindows(
        family=family,
        graphs=len(rows),
        against_random_split=sum(_window_open(row['cpm_window']['merge+split']) for row in rows),
        against_structural_split=sum(_window_open(row['cpm_window']['merge+structural']) for row in rows),
    )


@dataclass(frozen=True)
class QlrOracleVerdict:
    """The verdict of the Q_lr oracle run."""

    # the graphs Q_lr is scored on, and their counts of out-degree-zero nodes
    lfr_partitions: int
    dblp_subsamples: int
    lfr_dangling: int
    dblp_dangling: int
    granularity_graphs: int
    granularity_dangling: int
    clique_rings: int
    clique_ring_dangling: int
    # max |published - implementation| over every cover scored on those graphs
    convention_delta: float
    # max |`linkrank_modularity` - dense oracle| over the same covers
    oracle_delta: float
    # max |collapsed form - dense pair sum| at an exact PageRank vector, over every check
    algebra_error: float
    # max |oracle - printed analytic value| over the model network's eq-(21)/(22) grid
    ring_error: float


def qlr_oracle() -> QlrOracleVerdict:
    """Reduce `qlr_oracle.json` to its verdict."""
    data = run(QLR_ORACLE)
    ring_error = max(max(row['eq21_error'], row['eq22_max_error']) for row in data['ring']['weights'])
    covers = ('planted', 'singletons', 'one_community')
    algebra = max(
        *(row[name]['algebra_error'] for row in data['lfr'] for name in covers),
        *(row['algebra_error'] for row in data['constructed'].values()),
    )
    return QlrOracleVerdict(
        lfr_partitions=len(data['lfr']),
        dblp_subsamples=len(data['dblp']),
        lfr_dangling=int(data['summary']['lfr_dangling_total']),
        dblp_dangling=int(data['summary']['dblp_dangling_total']),
        granularity_graphs=len(data['granularity']),
        granularity_dangling=int(data['summary']['granularity_dangling_total']),
        clique_rings=len(data['clique_rings']),
        clique_ring_dangling=int(data['summary']['clique_ring_dangling_total']),
        convention_delta=float(data['summary']['max_convention_delta_on_paper_graphs']),
        oracle_delta=float(data['summary']['max_oracle_delta']),
        algebra_error=algebra,
        ring_error=ring_error,
    )


@dataclass(frozen=True)
class LinkCommunitiesReference:
    """The check of the link-communities reimplementation against `linkcomm`."""

    # the graphs compared, and those on which the two agreed on the links kept, the cut height, and every cover
    graphs: int
    agreed: int
    # the graphs compared, by kind: first-realization LFR graphs and `wiki-topcats` subsamples
    lfr: int
    wikitopcats: int
    # the number of fixed heights each graph was also cut at
    heights: int
    # dataset -> the share of arcs dropped by the reduction to one arc per node pair
    dropped: dict[str, float]


def link_communities_reference() -> LinkCommunitiesReference:
    """Reduce `link_communities_reference.json` to its counts and dropped-arc shares."""
    data = run(LINK_COMMUNITIES_REFERENCE)
    rows = data['rows']
    [heights] = {row['height_cuts'] for row in rows}
    return LinkCommunitiesReference(
        graphs=len(rows),
        agreed=int(data['agreed_on_everything']),
        lfr=sum(row['dataset'].startswith('lfr:') for row in rows),
        wikitopcats=sum(row['dataset'].startswith('wikitopcats:') for row in rows),
        heights=heights,
        dropped={
            row['dataset']: row['reverse_arcs_dropped'] / (row['links'] + row['reverse_arcs_dropped']) for row in rows
        },
    )


def lazar_example() -> tuple[float, int, int]:
    """Return the two disqualifications of Lázár et al.'s measure.

    Returns:
        The first mixing parameter from which the single all-node community outscores the planted cover on every LFR
        graph, the number of graphs whose noise ladder rises, and the number of graphs.

    Raises:
        ValueError: if no such mixing parameter exists, or the outscoring does not hold at every higher one.

    """
    rows = run(LAZAR_LADDERS)['records']
    by_mu: dict[float, list[bool]] = defaultdict(list)
    for row in rows:
        if row.get('family', 'lfr') != 'lfr':
            continue
        degenerate = row['degenerate']
        beats = row['truth']['Lazar'] > max(degenerate['single']['Lazar'], degenerate['singletons']['Lazar'])
        by_mu[row['requested_mu']].append(beats)
    failing = sorted(mu for mu, flags in by_mu.items() if not any(flags))
    if not failing or any(any(by_mu[mu]) for mu in by_mu if mu >= failing[0]):
        msg = (
            f'{LAZAR_LADDERS}: the all-node community does not outscore the planted cover on every graph '
            'from some mixing parameter upwards'
        )
        raise ValueError(msg)
    readings = noise_readings()
    rises = sum(not readings[row['stem'], 'Lazar'].falls for row in rows)
    return failing[0], rises, len(rows)


def _eq_rows(family: str, ladders: str = EQ_LADDERS) -> list[dict[str, Any]]:
    if family not in EQ_FAMILIES:
        msg = f'unknown family {family!r}; choose from {", ".join(EQ_FAMILIES)}'
        raise ValueError(msg)
    return [row for row in run(ladders)['records'] if row.get('family', 'lfr') == family]


def eq_failure(
    family: str = 'lfr', measure: str = 'EQ', subset: str = 'all', *, pooled: bool = False
) -> list[FailureCell]:
    """Summarize one measure of the EQ run in the form of :func:`failure_size`.

    Arguments:
        family: one of :data:`EQ_FAMILIES`.
        measure: one of :data:`EQ_MEASURES`.
        subset: one of :data:`LADDER_SUBSETS`.
        pooled: return one entry over every mixing parameter, with its `requested_mu` None.

    Returns:
        One entry per requested mixing parameter, ascending, or a single entry for DBLP or when pooled.

    """
    if measure not in EQ_MEASURES:
        msg = f'unknown measure {measure!r}; choose from {", ".join(EQ_MEASURES)}'
        raise ValueError(msg)
    rows = _eq_rows(family)
    if pooled:
        rows = [{**row, 'requested_mu': None} for row in rows]
    return _failure_cells(rows, family, measure, subset)


@dataclass(frozen=True)
class EqAgreement:
    """The position of EQ's merge-ladder maximum against Q_ov's and against the reference cover, over a family."""

    family: str
    graphs: int
    # the graphs on which each measure's maximum over the reference and the merge ladder is coarser than the reference
    eq_coarser: int
    q_ov_coarser: int
    # the graphs on which EQ's maximum is coarser than, the same as, or finer than Q_ov's
    eq_coarser_than_q_ov: int
    same: int
    eq_finer_than_q_ov: int
    # the graphs on which the reference cover beats every rung of both ladders
    eq_peaks: int
    q_ov_peaks: int


def eq_agreement(family: str = 'lfr') -> EqAgreement:
    """Count over a family's graphs whether EQ and Q_ov prefer the same granularity."""
    rows = _eq_rows(family)
    eq = [_preferred_k(row, 'EQ') for row in rows]
    q_ov = [_preferred_k(row, 'Q_ov') for row in rows]
    return EqAgreement(
        family=family,
        graphs=len(rows),
        eq_coarser=sum(k < row['true_k'] for k, row in zip(eq, rows, strict=True)),
        q_ov_coarser=sum(k < row['true_k'] for k, row in zip(q_ov, rows, strict=True)),
        eq_coarser_than_q_ov=sum(a < b for a, b in zip(eq, q_ov, strict=True)),
        same=sum(a == b for a, b in zip(eq, q_ov, strict=True)),
        eq_finer_than_q_ov=sum(a > b for a, b in zip(eq, q_ov, strict=True)),
        eq_peaks=sum(_score_gap(row, 'EQ') <= 0 for row in rows),
        q_ov_peaks=sum(_score_gap(row, 'Q_ov') <= 0 for row in rows),
    )


@dataclass(frozen=True)
class LadderChecks:
    """The checks `scripts/validate_quality_measures.py` prints, for a measure over a set of graphs.

    Each count is of graphs on which the planted cover scores at least as well as every cover on the named ladders.
    The exceptions are `noise`, which counts graphs whose mean score never rises resolvably from one noise level to
    the next (:func:`noise_readings`), and `beats_degenerate`, which counts those on which the planted cover scores
    strictly above both one community and all singletons.
    """

    family: str
    measure: str
    subset: str
    graphs: int
    peaks: int
    merge: int
    split: int
    structural_split: int
    # every random-merge ladder (one per seed) at once, None where any graph has none
    random_merges: int | None
    noise: int
    beats_degenerate: int


@dataclass(frozen=True)
class NoiseReading:
    """A measure's noise ladder on one graph, read from the level means of the redraw."""

    stem: str
    measure: str
    requested_mu: float | None
    # the first level whose mean rose above the level before it by more than the file's resolution, in standard
    # errors of the difference of the two means, None where no rise is resolved
    first_rise: float | None
    # the smallest step down between adjacent levels, the reference first, in standard errors of the difference,
    # negative where a mean rose at all
    weakest_step: float
    # whether some level's mean lies above the reference score
    above_reference: bool

    @property
    def falls(self) -> bool:
        """Return whether the ladder is passed, with no level's mean rising resolvably above the level before it."""
        return self.first_rise is None


def noise_readings() -> dict[tuple[str, str], NoiseReading]:
    """Read every redrawn noise ladder by graph and measure."""
    data = run(NOISE_DRAWS)
    resolution, tolerance = data['resolution'], data['tolerance']
    readings = {}
    for record in data['records']:
        for measure, reference in record['truth'].items():
            previous_mean, previous_error = reference, 0.0
            first_rise, weakest, above = None, math.inf, False
            for rung in record['noise']:
                mean, error = rung[measure]['mean'], rung[measure]['error']
                spread, rise = math.hypot(error, previous_error), mean - previous_mean
                if first_rise is None and rise > max(resolution * spread, tolerance):
                    first_rise = rung['level']
                if spread:
                    weakest = min(weakest, -rise / spread)
                elif rise > tolerance:
                    weakest = -math.inf
                above = above or mean > reference + tolerance
                previous_mean, previous_error = mean, error
            readings[record['stem'], measure] = NoiseReading(
                stem=record['stem'],
                measure=measure,
                requested_mu=record['requested_mu'],
                first_rise=first_rise,
                weakest_step=weakest,
                above_reference=above,
            )
    return readings


def noise_draw_count() -> int:
    """Return the number of times the redraw drew each noise level."""
    return run(NOISE_DRAWS)['draws']


def single_draw_noise(measure: str, stems: Collection[str]) -> tuple[tuple[int, ...], tuple[tuple[str, float], ...]]:
    """Read each draw of the redraw as a ladder of its own.

    Returns:
        For each draw, the number of the named graphs on which that single ladder rises between two levels (the
        reference first, beyond the file's tolerance), and every drawn cover that outscores the reference, as its
        graph and noise level.

    """
    data = run(NOISE_DRAWS)
    wanted = set(stems)
    rising = [0] * data['draws']
    above: list[tuple[str, float]] = []
    found = 0
    for record in data['records']:
        if record['stem'] not in wanted:
            continue
        found += 1
        reference = record['truth'][measure]
        for draw in range(data['draws']):
            ladder = [reference, *(rung[measure]['draws'][draw] for rung in record['noise'])]
            rising[draw] += any(after > before + data['tolerance'] for before, after in pairwise(ladder))
            above.extend(
                (record['stem'], rung['level'])
                for rung, score in zip(record['noise'], ladder[1:], strict=True)
                if score > reference + data['tolerance']
            )
    if found != len(wanted):
        msg = f'{NOISE_DRAWS} holds {found} of the {len(wanted)} graphs asked for'
        raise MissingResultError(msg)
    return tuple(rising), tuple(above)


def eq_checks(family: str = 'lfr', measure: str = 'EQ', subset: str = 'all', ladders: str = EQ_LADDERS) -> LadderChecks:
    """Count the validation script's checks for one measure of the EQ run."""
    if measure not in run(ladders)['measures']:
        msg = f'unknown measure {measure!r}; {ladders} holds {", ".join(run(ladders)["measures"])}'
        raise ValueError(msg)
    if subset not in LADDER_SUBSETS:
        msg = f'unknown subset {subset!r}; choose from {", ".join(LADDER_SUBSETS)}'
        raise ValueError(msg)
    rows = [
        row
        for row in _eq_rows(family, ladders)
        if subset == 'all' or (row['overlap_pct'] == 0) == (subset == 'partition')
    ]

    def beats(row: dict[str, Any], rungs: list[dict[str, Any]]) -> bool:
        return all(row['truth'][measure] >= rung[measure] for rung in rungs)

    readings = noise_readings()

    def falls(row: dict[str, Any]) -> bool:
        return readings[row['stem'], measure].falls

    def above_degenerate(row: dict[str, Any]) -> bool:
        degenerate = row['degenerate']
        return row['truth'][measure] > max(degenerate['single'][measure], degenerate['singletons'][measure])

    return LadderChecks(
        family=family,
        measure=measure,
        subset=subset,
        graphs=len(rows),
        peaks=sum(beats(row, row['merge'] + row['split']) for row in rows),
        merge=sum(beats(row, row['merge']) for row in rows),
        split=sum(beats(row, row['split']) for row in rows),
        structural_split=sum(beats(row, row['split_structural']) for row in rows),
        random_merges=(
            sum(all(beats(row, ladder['rungs']) for ladder in row['merge_random']) for row in rows)
            if all(row['merge_random'] for row in rows)
            else None
        ),
        noise=sum(falls(row) for row in rows),
        beats_degenerate=sum(above_degenerate(row) for row in rows),
    )


def eq_structural_score_gap(family: str = 'lfr', measure: str = 'EQ', subset: str = 'all') -> tuple[float, float]:
    """Return the median and largest amount by which the best structurally split cover outscores the reference cover."""
    rows = [row for row in _eq_rows(family) if subset == 'all' or (row['overlap_pct'] == 0) == (subset == 'partition')]
    score_gap = [max(rung[measure] for rung in row['split_structural']) - row['truth'][measure] for row in rows]
    return _median_float(score_gap), max(score_gap)


@dataclass(frozen=True)
class QdsChecks:
    """Q_ds^ov's protocol verdicts over a mixing range of the two planted suites.

    The counts follow :class:`LadderChecks`, and `one_community_preferred` counts graphs on which the whole-graph
    cover scores at least as well as the planted one.
    """

    stratum: str
    graphs: int
    merge: int
    split: int
    structural: int
    noise: int
    beats_degenerate: int
    one_community_preferred: int
    # for each graph the structural ladder beats, the peak's community count minus the planted count
    structural_offsets: tuple[int, ...]
    worst_structural_margin: float


def _qds_rows(stratum: str) -> list[dict[str, Any]]:
    if stratum not in ('all', 'detectable', 'undetectable'):
        msg = f'unknown stratum {stratum!r}'
        raise ValueError(msg)
    rows = run(QDS_LADDERS)['records']
    if stratum == 'all':
        return rows
    detectable = stratum == 'detectable'
    return [row for row in rows if (row['requested_mu'] <= QDS_DETECTABLE_MU) == detectable]


def qds_oracle() -> dict[str, Any]:
    """Return the deposited oracle verdict."""
    verdict = run(QDS_LADDERS)['oracle']
    if not verdict['passed']:
        msg = 'the deposited qds_ladders oracle did not pass; the producer should have refused this file'
        raise MissingResultError(msg)
    return verdict


def qds_checks(stratum: str = 'detectable') -> QdsChecks:
    """Count Q_ds^ov's ladder verdicts over one mixing range, with the structural ladder read at depth."""
    rows = _qds_rows(stratum)

    def beats(row: dict[str, Any], ladder: str) -> bool:
        return all(row['truth']['Q_ds_ov'] >= rung['Q_ds_ov'] for rung in row[ladder])

    readings = noise_readings()

    def falls(row: dict[str, Any]) -> bool:
        return readings[row['stem'], 'Q_ds_ov'].falls

    offsets, margins = [], []
    for row in rows:
        best = max(row['split_structural'], key=lambda rung: rung['Q_ds_ov'])
        if best['Q_ds_ov'] > row['truth']['Q_ds_ov']:
            offsets.append(best['k'] - row['true_k'])
            margins.append(best['Q_ds_ov'] - row['truth']['Q_ds_ov'])
    return QdsChecks(
        stratum=stratum,
        graphs=len(rows),
        merge=sum(beats(row, 'merge') for row in rows),
        split=sum(beats(row, 'split') for row in rows),
        structural=sum(beats(row, 'split_structural') for row in rows),
        noise=sum(falls(row) for row in rows),
        beats_degenerate=sum(
            row['truth']['Q_ds_ov']
            > max(row['degenerate']['single']['Q_ds_ov'], row['degenerate']['singletons']['Q_ds_ov'])
            for row in rows
        ),
        one_community_preferred=sum(row['degenerate']['single']['Q_ds_ov'] >= row['truth']['Q_ds_ov'] for row in rows),
        structural_offsets=tuple(sorted(offsets)),
        worst_structural_margin=max(margins, default=0.0),
    )


@dataclass(frozen=True)
class PublicQov:
    """The values cdlib's `link_modularity` returns where Nicosia's definition fixes the answer."""

    cdlib_version: str
    # the single-community cover of structureless G(n, p) graphs, which condition (i) requires to score zero
    structureless_graphs: int
    structureless_low: float
    structureless_high: float
    # the largest magnitude this project's `modularity_ov` returns on the same covers
    coverchecks_structureless: float
    # zero-overlap graphs of the published LFR suite, and those on which cdlib scores the single community above
    # the planted partition
    lfr_graphs: int
    lfr_single_above_planted: int
    lfr_single_low: float
    lfr_planted_high: float
    karate_single: float
    karate_louvain: float
    # cdlib's other overlapping modularity, Lázár et al.'s, against its written definition
    lazar_covers: int = 0
    lazar_largest_difference: float = math.nan
    # whether NetworkX refuses a cover and igraph takes partitions only
    networkx_refuses_cover: bool = False
    igraph_partition_only: bool = False
    # every library's version as the check found it, and the day it ran (ISO)
    versions: tuple[tuple[str, str], ...] = ()
    checked: str = ''
    # graph-tool, where installed: the covers given to its `modularity`, how many overlap, and the largest distance
    # from Newman's modularity of the partition by shared memberships
    graph_tool_covers: int = 0
    graph_tool_overlapping: int = 0
    graph_tool_largest_difference: float = math.nan


def public_q_ov(name: str = PUBLIC_Q_OV) -> PublicQov:
    """Summarize the check of cdlib's Q_ov against Nicosia's condition (i).

    Arguments:
        name: :data:`PUBLIC_Q_OV` (the pinned versions) or :data:`PUBLIC_Q_OV_LATEST` (the latest, with graph-tool).

    """
    payload = run(name)
    singles = [row['single'] for row in payload['structureless']]
    lfr = payload['lfr_partitions']
    graph_tool = payload.get('other_implementations', {}).get('graph_tool')
    return PublicQov(
        versions=tuple(payload['versions'].items()),
        checked=payload.get('checked', ''),
        **(
            {}
            if not graph_tool
            else {
                'graph_tool_covers': len(graph_tool['covers']),
                'graph_tool_overlapping': sum(row['overlapping'] for row in graph_tool['covers']),
                'graph_tool_largest_difference': graph_tool['largest_difference'],
            }
        ),  # ty: ignore[invalid-argument-type]
        cdlib_version=payload['versions']['cdlib'],
        structureless_graphs=len(singles),
        structureless_low=min(s['cdlib'] for s in singles),
        structureless_high=max(s['cdlib'] for s in singles),
        coverchecks_structureless=max(abs(s['mltc']) for s in singles),
        lfr_graphs=len(lfr),
        lfr_single_above_planted=sum(row['single']['cdlib'] > row['planted']['cdlib'] for row in lfr),
        lfr_single_low=min(row['single']['cdlib'] for row in lfr),
        lfr_planted_high=max(row['planted']['cdlib'] for row in lfr),
        karate_single=payload['karate']['single']['cdlib'],
        karate_louvain=payload['karate']['louvain']['cdlib'],
        **(
            {}
            if 'other_implementations' not in payload
            else {
                'lazar_covers': len(payload['other_implementations']['lazar']),
                'lazar_largest_difference': payload['other_implementations']['lazar_largest_difference'],
                'networkx_refuses_cover': payload['other_implementations']['networkx_refuses_a_cover']
                == 'NotAPartition',
                'igraph_partition_only': '(self, membership,'
                in payload['other_implementations']['igraph_modularity_signature'],
            }
        ),
    )
