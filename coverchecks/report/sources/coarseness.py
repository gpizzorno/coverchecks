"""Module for reading the coarseness of a cover."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean, median
from typing import cast

from coverchecks.report.sources.core import (
    COARSENESS_MEASURES,
    PRODUCERS,
    STABILITY_STRATA,
    _by_graph,
    _stability_file,
    run,
    setting_points,
)
from coverchecks.report.sources.shapes import cover_shapes
from coverchecks.report.sources.stability import _rank_or_none

PRODUCERS['cover_resolution.json'] = 'python scripts/eval_cover_resolution.py'


def truth_resolution(suite: str = 'lfr-om2') -> dict[str, dict[str, float]]:
    """Return the resolution of each graph's planted cover."""
    return run(_stability_file(suite))['truth']


@dataclass(frozen=True)
class CoarsenessSummary:
    """A summary of how stability, Q_ov, and accuracy vary with resolution across a method's settings."""

    method: str
    suite: str
    stratum: str
    measure: str
    graphs: int
    # the median over graphs of Spearman's rho across the settings, and the number of negative coefficients
    stability: tuple[float, int]
    q_ov: tuple[float, int]
    accuracy: tuple[float, int]
    # the median over graphs of the settings' mean resolution, as a ratio to the planted cover's
    ratio_to_truth: float


def coarseness_summary(
    method: str, suite: str = 'lfr-om2', stratum: str = 'detectable', measure: str = COARSENESS_MEASURES[0]
) -> CoarsenessSummary | None:
    """Correlate resolution with stability, Q_ov, and accuracy across one method's settings, graph by graph."""
    keep = dict(STABILITY_STRATA)[stratum]
    truth = truth_resolution(suite)
    per_graph = []
    for stem, points in _by_graph(setting_points(suite), method).items():
        if not keep(points[0].mixing) or points[0].resolution is None:
            continue
        values = [p.resolution[measure] for p in points]  # ty: ignore[not-subscriptable]
        per_graph.append(
            (
                _rank_or_none([p.stability for p in points], values),
                _rank_or_none([p.q_ov for p in points], values),
                _rank_or_none([p.accuracy for p in points], values),
                fmean(values) / truth[stem][measure] if truth[stem][measure] else math.nan,
            )
        )
    if not per_graph:
        return None

    def summarise(column: int) -> tuple[float, int]:
        values = cast('list[float]', [row[column] for row in per_graph if row[column] is not None])
        return (median(values) if values else math.nan, sum(1 for v in values if v < 0))

    return CoarsenessSummary(
        method=method,
        suite=suite,
        stratum=stratum,
        measure=measure,
        graphs=sum(1 for row in per_graph if row[0] is not None),
        stability=summarise(0),
        q_ov=summarise(1),
        accuracy=summarise(2),
        ratio_to_truth=median(row[3] for row in per_graph),
    )


@dataclass(frozen=True)
class RealCoarseness:
    """The resolution and the two reference-free instruments of a real-data configuration."""

    corpus: str
    method: str
    arm: str
    resolution: dict[str, float]
    stability: float
    q_ov: float


def real_coarseness() -> list[RealCoarseness]:
    """Return every real-data configuration whose covers were kept, joined to its row of the cover-shape table."""
    shapes = {(c.corpus, c.method.lower(), c.arm): c for c in cover_shapes()}
    rows = []
    for row in run('cover_resolution.json'):
        shape = shapes[row['corpus'], row['method'].lower(), row['arm']]
        rows.append(
            RealCoarseness(
                corpus=row['corpus'],
                method=shape.method,
                arm=row['arm'],
                resolution={m: float(row[m]) for m in COARSENESS_MEASURES},
                stability=float(shape.omega),  # ty: ignore[invalid-argument-type]
                q_ov=float(shape.q_ov),
            )
        )
    return rows


@dataclass(frozen=True)
class CoarsenessVerdict:
    """The preference of each instrument for the coarser of a method's two weight configurations on one dataset."""

    corpus: str
    method: str
    coarser_arm: str
    # whether the more stable configuration, and the configuration with the higher Q_ov, is the coarser one
    stability_prefers_coarser: bool
    q_ov_prefers_coarser: bool


def real_coarseness_verdicts(measure: str = COARSENESS_MEASURES[0]) -> list[CoarsenessVerdict]:
    """Return, for each pair of weight configurations, whether each instrument prefers the coarser configuration."""
    by_pair: dict[tuple[str, str], list[RealCoarseness]] = defaultdict(list)
    for row in real_coarseness():
        by_pair[row.corpus, row.method].append(row)
    verdicts = []
    for (corpus, method), arms in sorted(by_pair.items()):
        if len(arms) != 2:  # noqa: PLR2004
            continue
        coarser = min(arms, key=lambda a: a.resolution[measure])
        finer = max(arms, key=lambda a: a.resolution[measure])
        verdicts.append(
            CoarsenessVerdict(
                corpus=corpus,
                method=method,
                coarser_arm=coarser.arm,
                stability_prefers_coarser=coarser.stability > finer.stability,
                q_ov_prefers_coarser=coarser.q_ov > finer.q_ov,
            )
        )
    return verdicts
