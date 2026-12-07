"""Module for reading consensus clustering."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from statistics import fmean

from coverchecks.report.sources import core
from coverchecks.report.sources.core import MissingResultError, run

# analysed consensus curve for each dataset
CONSENSUS_CURVES: dict[str, str] = {
    'Advogato': 'consensus_curve_advogato_undir.json',
    'Enron': 'consensus_curve_enron_undir.json',
    'email-Eu-core': 'consensus_curve_euemail_undir.json',
    'LFR mu=0.3': 'consensus_curve_lfr30_undir.json',
    'LFR mu=0.5': 'consensus_curve_lfr50_undir.json',
    'LFR mu=0.6': 'consensus_curve_lfr60_undir.json',
}
CONSENSUS_TRANSFER_CORPORA: tuple[str, ...] = ('Advogato', 'Enron')
CONSENSUS_PLANTED: dict[float, str] = {0.3: 'LFR mu=0.3', 0.5: 'LFR mu=0.5', 0.6: 'LFR mu=0.6'}
CONSENSUS_INTERVALS = ('t', 'stream', 'jackknife')
# draws of the paired stream bootstrap, as in `analyse_consensus.stream_intervals`
PAIRED_DOUBLING_DRAWS = 5000


@dataclass(frozen=True)
class Consensus:
    """A consensus setting, with the agreement between its independent streams and the shape of its cover."""

    tau: float
    n_runs: int
    omega: float
    omega_low: float
    omega_high: float
    k: float
    overlap_pct: float
    # intervals that resample streams rather than stream pairs, and a leave-one-stream-out jackknife
    # NaN where the analysis file lacks them
    stream_low: float = math.nan
    stream_high: float = math.nan
    jackknife_low: float = math.nan
    jackknife_high: float = math.nan
    streams: int = 0

    def interval(self, kind: str = 't') -> tuple[float, float]:
        """Return the interval under one construction."""
        return {
            't': (self.omega_low, self.omega_high),
            'stream': (self.stream_low, self.stream_high),
            'jackknife': (self.jackknife_low, self.jackknife_high),
        }[kind]

    def resolved_against(self, other: Consensus) -> bool:
        """Return whether this setting's agreement is distinguishable from another's.

        Arguments:
            other: the setting to compare against, normally the previous doubling.

        Returns:
            False when the intervals overlap.

        """
        return self.omega_low > other.omega_high or other.omega_low > self.omega_high


def consensus_curve(tau: float | None = None, corpus: str = 'Advogato') -> list[Consensus]:
    """Return one dataset's consensus sweep, ascending in run count.

    Arguments:
        tau: keep only this co-association threshold, or None for every threshold.
        corpus: a key of :data:`CONSENSUS_CURVES`.

    Returns:
        One :class:`Consensus` per setting.

    Raises:
        MissingResultError: if the sweep has not been analysed.
        ValueError: if `corpus` has no consensus sweep.

    """
    if corpus not in CONSENSUS_CURVES:
        msg = f'no consensus sweep for {corpus!r}. Choose from {", ".join(CONSENSUS_CURVES)}'
        raise ValueError(msg)
    return _consensus_cells(CONSENSUS_CURVES[corpus], tau)


def _consensus_cells(name: str, tau: float | None = None) -> list[Consensus]:
    """Read an analysed consensus sweep, ascending in threshold then run count."""
    cells = run(name)['cells']
    return [
        Consensus(
            tau=float(cell['tau']),
            n_runs=int(cell['n_runs']),
            omega=float(cell['omega']),
            omega_low=float(cell['omega_low']),
            omega_high=float(cell['omega_high']),
            k=float(cell['k_mean']),
            overlap_pct=float(cell['overlap_pct']),
            **{
                field: float(cell.get(field, math.nan))
                for field in ('stream_low', 'stream_high', 'jackknife_low', 'jackknife_high')
            },
            streams=int(cell.get('streams', 0)),
        )
        for cell in sorted(cells, key=lambda c: (c['tau'], c['n_runs']))
        if tau is None or float(cell['tau']) == tau
    ]


@dataclass(frozen=True)
class ConsensusStreams:
    """A consensus setting."""

    tau: float
    n_runs: int
    streams: int
    # the share of the graph's nodes in no community of a stream's final cover, as a mean over streams
    unassigned_pct: float
    # wall-clock hours of the slowest stream at this setting
    hours_max: float
    # the mean Omega of the streams' final covers against the planted cover, NaN on a graph without one
    accuracy: float


def consensus_streams(corpus: str, tau: float | None = None) -> list[ConsensusStreams]:
    """Return a dataset's consensus settings, ascending in threshold then run count.

    The settings are read from the `results.csv` of each stream's run directory.

    Arguments:
        corpus: a key of :data:`CONSENSUS_CURVES`.
        tau: one threshold, or None for both.

    Returns:
        One :class:`ConsensusStreams` per setting.

    Raises:
        MissingResultError: if the sweep's stream directories are absent.

    """
    prefix = run(CONSENSUS_CURVES[corpus])['prefix']
    rows: dict[tuple[float, int], list[dict[str, str]]] = defaultdict(list)
    paths = sorted(core.RUNS.glob(f'{prefix}consensus_tau*_s*/results.csv'))
    if not paths:
        msg = f'no stream results under {core.RUNS}/{prefix}consensus_tau*_s*. Pull the run directories'
        raise MissingResultError(msg)
    for path in paths:
        with path.open() as handle:
            for row in csv.DictReader(handle):
                rows[float(row['tau']), int(float(row['n_runs']))].append(row)

    def mean(group: list[dict[str, str]], column: str) -> float:
        values = [float(row[column]) for row in group if row.get(column) not in (None, '')]
        return fmean(values) if values else math.nan

    return [
        ConsensusStreams(
            tau=key[0],
            n_runs=key[1],
            streams=len(group),
            unassigned_pct=100.0 - mean(group, 'shape_coverage_pct_mean'),
            hours_max=max(float(row['runtime_seconds']) for row in group) / 3600,
            accuracy=mean(group, 'gt_omega_mean'),
        )
        for key, group in sorted(rows.items())
        if tau is None or key[0] == tau
    ]


@dataclass(frozen=True)
class ConsensusWeighting:
    """A consensus setting run twice from the same base runs, re-clustering with and without the weights."""

    tau: float
    n_runs: int
    streams: int
    # cross-stream agreement (mean pairwise Omega) of each configuration
    weighted: float
    unweighted: float
    # weighted minus unweighted, with a 95 percent interval from resampling the same streams for both configurations
    difference: float
    difference_low: float
    difference_high: float
    weighted_overlap_pct: float
    unweighted_overlap_pct: float
    weighted_k: float
    unweighted_k: float
    weighted_unassigned_pct: float
    unweighted_unassigned_pct: float


def consensus_weighting(dataset: str = 'advogato') -> list[ConsensusWeighting]:
    """Return the co-association weighting check, ascending in threshold then run count."""
    cells = run(f'consensus_weighting_{dataset}.json')['cells']
    return [
        ConsensusWeighting(
            tau=float(c['tau']),
            n_runs=int(c['n_runs']),
            streams=int(c['streams']),
            weighted=float(c['weighted']['omega']),
            unweighted=float(c['unweighted']['omega']),
            difference=float(c['weighted_minus_unweighted']['difference']),
            difference_low=float(c['weighted_minus_unweighted']['low']),
            difference_high=float(c['weighted_minus_unweighted']['high']),
            weighted_overlap_pct=float(c['weighted']['overlap_pct']),
            unweighted_overlap_pct=float(c['unweighted']['overlap_pct']),
            weighted_k=float(c['weighted']['k_mean']),
            unweighted_k=float(c['unweighted']['k_mean']),
            weighted_unassigned_pct=float(c['weighted']['unassigned_pct']),
            unweighted_unassigned_pct=float(c['unweighted']['unassigned_pct']),
        )
        for c in sorted(cells, key=lambda c: (c['tau'], c['n_runs']))
    ]


@dataclass(frozen=True)
class DoublingVerdict:
    """The doublings of a dataset's consensus curve at one threshold that separate under one interval construction."""

    corpus: str
    tau: float
    interval: str
    doublings: int
    resolved: tuple[int, ...]
    span_resolved: bool


def consensus_doublings(corpus: str = 'Advogato') -> list[DoublingVerdict]:
    """Re-assess the consensus doubling claims under every interval construction."""
    cells = consensus_curve(corpus=corpus)
    verdicts = []
    for tau in sorted({c.tau for c in cells}):
        curve = [c for c in cells if c.tau == tau]
        for kind in CONSENSUS_INTERVALS:

            def separated(a: Consensus, b: Consensus, kind: str = kind) -> bool:
                (a_low, a_high), (b_low, b_high) = a.interval(kind), b.interval(kind)
                return b_low > a_high or a_low > b_high

            verdicts.append(
                DoublingVerdict(
                    corpus=corpus,
                    tau=tau,
                    interval=kind,
                    doublings=len(curve) - 1,
                    resolved=tuple(b.n_runs for a, b in pairwise(curve) if separated(a, b)),
                    span_resolved=curve[-1].interval(kind)[0] > curve[0].interval(kind)[1],
                )
            )
    return verdicts


@dataclass(frozen=True)
class PairedDoubling:
    """A doubling of a consensus curve, judged on the paired difference of its two settings."""

    corpus: str
    tau: float
    # the larger run count of the two
    n_runs: int
    # agreement at `n_runs` minus agreement at half as many, with a 95 percent interval
    difference: float
    low: float
    high: float

    @property
    def resolved(self) -> bool:
        """Return whether the interval on the difference excludes zero."""
        return self.low > 0 or self.high < 0


def consensus_paired_doublings(corpus: str = 'Advogato') -> list[PairedDoubling]:
    """Judge each doubling of a consensus curve on the difference between its two settings.

    The streams are the same at every run count, so two settings of a curve are paired and judged on
    their difference. Resampling draws the streams with replacement, the same draw for both settings, and
    each setting's agreement is recomputed over pairs of distinct streams.

    Raises:
        ValueError: if two settings of a curve hold different streams, a setting holds fewer than two, or no resample
            draws two distinct streams.

    """
    import random  # noqa: PLC0415

    cells = sorted(run(CONSENSUS_CURVES[corpus])['cells'], key=lambda c: (c['tau'], c['n_runs']))

    def mean_over(matrix: list[list[float]], indices: list[int]) -> float | None:
        values = [matrix[a][b] for i, a in enumerate(indices) for b in indices[i + 1 :] if a != b]
        return sum(values) / len(values) if values else None

    verdicts = []
    for tau in sorted({cell['tau'] for cell in cells}):
        curve = [cell for cell in cells if cell['tau'] == tau]
        for before, after in pairwise(curve):
            first, second = before['omega_matrix'], after['omega_matrix']
            count = len(first)
            if len(second) != count:
                msg = f'{corpus}: the cells at {before["n_runs"]} and {after["n_runs"]} runs hold different streams'
                raise ValueError(msg)
            if count < 2:  # noqa: PLR2004
                msg = (
                    f'{corpus}: the cells at {before["n_runs"]} and {after["n_runs"]} runs hold fewer than two streams'
                )
                raise ValueError(msg)
            rng = random.Random(42)  # resampling seed
            replicates = []
            for _ in range(PAIRED_DOUBLING_DRAWS):
                indices = [rng.randrange(count) for _ in range(count)]
                a, b = mean_over(first, indices), mean_over(second, indices)
                if a is not None and b is not None:
                    replicates.append(b - a)
            if not replicates:
                msg = f'{corpus}: no resample at {after["n_runs"]} runs drew two distinct streams'
                raise ValueError(msg)
            replicates.sort()
            whole = list(range(count))
            verdicts.append(
                PairedDoubling(
                    corpus=corpus,
                    tau=float(tau),
                    n_runs=int(after['n_runs']),
                    difference=mean_over(second, whole) - mean_over(first, whole),  # ty: ignore[unsupported-operator]
                    low=replicates[int(0.025 * len(replicates))],
                    high=replicates[min(len(replicates) - 1, int(0.975 * len(replicates)))],
                )
            )
    return verdicts
