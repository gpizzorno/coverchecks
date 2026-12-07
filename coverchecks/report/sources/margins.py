"""Module for reading each index's margin over the baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from coverchecks.report.sources.core import run

# the three-index reading of the margin
INDEX_MARGIN = 'index_margin.json'
MARGIN_INDICES: dict[str, str] = {
    'omega': '\\(\\Omega\\)',
    'onmi_max': '\\(\\text{NMI}_{\\max}\\)',
    'f1': '\\(F_1\\)',
}
MARGIN_SUITES: dict[str, str] = {
    'om2': 'Main',
    'om3': 'Three-membership',
}
# the bands of detected overlap, in percent of nodes
_BAND_EDGES = (1.0, 10.0)
MEASURE_GAP_BANDS: tuple[tuple[str, Any], ...] = (
    ('at most 1', lambda pct: pct <= _BAND_EDGES[0]),
    ('1 to 10', lambda pct: _BAND_EDGES[0] < pct <= _BAND_EDGES[1]),
    ('more than 10', lambda pct: pct > _BAND_EDGES[1]),
)


@dataclass(frozen=True)
class IndexMarginCell:
    """An index's margin over the baseline, at one planted-overlap level of one suite."""

    suite: str
    index: str
    planted_overlap: float
    graphs: int
    # paired graph by graph, at the setting selected by Omega
    margin: float
    # standard deviation of the paired per-graph margins
    margin_sd: float
    margin_min: float
    # the number of graphs on which the margin is positive
    positive: int
    # the same margin with this index selecting its own best setting
    margin_own: float


@dataclass(frozen=True)
class IndexMarginShape:
    """The shape of an index's margin across the planted-overlap levels of one suite."""

    suite: str
    index: str
    # the overlap levels that plant any overlap, in order
    levels: list[float]
    margins: list[float]
    peak_at: float
    # whether the margin falls back from its peak at the highest overlap level
    turns: bool
    monotone: bool


def index_margins() -> list[IndexMarginCell]:
    """Read the margin over the baseline under each of the three accuracy indices.

    Zero-overlap levels are dropped.

    Returns:
        One entry per (suite, planted-overlap level, index), in the criteria paper's reading order.

    Raises:
        MissingResultError: if the result file has not been produced.

    """
    payload = run(INDEX_MARGIN)
    return [
        IndexMarginCell(
            suite=cell['suite'],
            index=index,
            planted_overlap=float(cell['planted_overlap']),
            graphs=int(cell['graphs']),
            margin=float(cell[f'margin_{index}']),
            margin_sd=float(cell[f'margin_sd_{index}']),
            margin_min=float(cell[f'margin_min_{index}']),
            positive=int(cell[f'positive_{index}']),
            margin_own=float(cell[f'margin_{index}_own']),
        )
        for suite in MARGIN_SUITES
        for cell in payload['summary']
        if cell['suite'] == suite and cell['planted_overlap'] > 0
        for index in MARGIN_INDICES
    ]


def index_margin_shapes() -> list[IndexMarginShape]:
    """Read whether each index's margin turns back at the highest planted-overlap level.

    Returns:
        One entry per (suite, index), in the criteria paper's reading order.

    Raises:
        MissingResultError: if the result file has not been produced.

    """
    payload = {(entry['suite'], entry['index']): entry for entry in run(INDEX_MARGIN)['turns']}
    return [
        IndexMarginShape(
            suite=suite,
            index=index,
            levels=[float(level) for level in payload[suite, index]['levels'][1:]],
            margins=[float(margin) for margin in payload[suite, index]['margins'][1:]],
            peak_at=float(payload[suite, index]['peak_at']),
            turns=bool(payload[suite, index]['turns']),
            monotone=bool(payload[suite, index]['monotone']),
        )
        for suite in MARGIN_SUITES
        for index in MARGIN_INDICES
    ]


@dataclass(frozen=True)
class MeasureGap:
    """A band of detected overlap, with the two agreement indices computed on the same covers."""

    # the amount of multiple membership the partition index is asked to discard
    band: str
    cells: int
    overlap_pct: float
    ari: float
    omega: float
    gap: float


def measure_gap() -> tuple[list[MeasureGap], MeasureGap]:
    """Return the comparison of ARI with Omega by band of detected overlap, and over every cell.

    Both indices measure agreement between runs on the same pairs of covers, not accuracy against a reference.

    Returns:
        The bands ascending, and the summary over every cell.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    payload = run('accuracy_measures.json')
    build = lambda row: MeasureGap(  # noqa: E731
        band=row['bin'],
        cells=int(row['cells']),
        overlap_pct=float(row['overlap_pct']),
        ari=float(row['ari']),
        omega=float(row['omega']),
        gap=float(row['gap']),
    )
    return [build(row) for row in payload['bins']], build(payload['overall'])
