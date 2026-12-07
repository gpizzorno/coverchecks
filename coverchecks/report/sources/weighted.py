"""Module for reading the weighted suites, each method with and without the edge weights, and the contrast suite."""

from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import fmean
from typing import TYPE_CHECKING, cast

from coverchecks.report.sources.core import (
    OSLOM_DEFAULT,
    PRODUCERS,
    MissingResultError,
    planted_graphs,
    run,
    weight_arms,
)

if TYPE_CHECKING:
    from coverchecks.report.sources.core import WeightArm

WEIGHTED_METHODS = ('SLPA', 'ego-splitting', 'CD-DAWN')
PRODUCERS['weighted_methods.json'] = 'python scripts/analyse_weighted_methods.py   (reads runs/wmet_*, wbat_slpa_*)'
WEIGHT_MAP = 'weight_map.json'
PRODUCERS[WEIGHT_MAP] = 'python scripts/analyse_weight_map.py --workers 8'
WEIGHT_MAP_DEPTH = '10/50'
WEIGHT_MAP_READINGS: dict[str, dict[str, str]] = {
    'depth 3/3': {'depth': '3/3'},
    'NMI_max': {'measure': 'accuracy_nmi'},
    'F1': {'measure': 'accuracy_f1'},
    'default setting': {'protocol': 'default'},
    'default setting at 3/3': {'protocol': 'default', 'depth': '3/3'},
}


def weighted_suite_design() -> tuple[int, int]:
    """Return the weighted suite's number of realizations and of seeds."""
    cells = [c for c in run('weighted_battery.json')['cells'] if c['method'] == 'OSLOM']
    [seeds] = {int(c['seeds']) for c in cells}
    return len({int(c['realisation']) for c in cells}), seeds


def weight_arm_deltas() -> list[WeightArm]:
    """Return the `-uw` configuration minus the `-w` configuration, paired on the graph.

    Returns:
        One :class:`WeightArm` per graph, with the differences as its `gt_omega` and `overlap_pct`.

    Raises:
        ValueError: if a graph is missing one of the two configurations.

    """
    arms = weight_arms()
    weighted = {a.stem: a for a in arms if a.arm == 'weighted'}
    deltas = []
    for arm in arms:
        if arm.arm != 'unweighted':
            continue
        if arm.stem not in weighted:
            msg = f'{arm.stem} has an unweighted arm but no weighted one to pair it against'
            raise ValueError(msg)
        other = weighted[arm.stem]
        deltas.append(
            replace(
                arm,
                arm='unweighted - weighted',
                gt_omega=arm.gt_omega - other.gt_omega,
                overlap_pct=arm.overlap_pct - other.overlap_pct,
            ),
        )
    return deltas


@dataclass(frozen=True)
class WeightMapGraph:
    """Both configurations of a method on one graph of the contrast suite or of the weights-only suite."""

    suite: str
    method: str
    stem: str
    realisation: int
    # the requested mixing parameter, None on the weights-only suite, with its topology rewired
    mu: float | None
    weight_mu: float
    # 'power law' or 'two-level', and the planted community sizes, '30-100' (LFR's) or '150-300'
    channel: str
    communities: str
    planted_overlap_pct: float
    unweighted: float
    weighted: float
    # measured on the graph, the contrast and the shares of edges and of weight that cross a community boundary
    contrast: float
    realised_mu: float
    realised_weight_mu: float
    # seeds behind each configuration's accuracy at every setting
    seeds: int = 0

    @property
    def gain(self) -> float:
        """Return the accuracy gained by withholding the weights."""
        return self.unweighted - self.weighted


def weight_map_graphs(
    suite: str = 'map',
    method: str = 'OSLOM',
    depth: str = WEIGHT_MAP_DEPTH,
    measure: str = 'accuracy',
    protocol: str = 'oracle',
) -> list[WeightMapGraph]:
    """Return both configurations on every graph of one suite, each under `protocol`.

    Arguments:
        suite: 'map' or 'weight-only'.
        method: 'OSLOM' or 'Leiden', with `depth` ignored for 'Leiden'.
        depth: OSLOM's search depth, '10/50' or '3/3'.
        measure: 'accuracy' (Omega), 'accuracy_nmi', or 'accuracy_f1', against the planted cover.
        protocol: ``'oracle'`` (each configuration's best setting) or ``'default'`` (OSLOM's documented default
            for both).

    Raises:
        MissingResultError: if the file holds no such graph.
        ValueError: on an unknown protocol, or the default protocol for a method that has none.

    """
    data = run(WEIGHT_MAP)
    column = data['fields'].index(measure)
    grid = data['settings'][method]['grid']
    if protocol == 'oracle':

        def pick(values: list[list[float]]) -> float:
            return max(value[column] for value in values)
    elif protocol == 'default' and method == 'OSLOM':
        position = grid.index(list(OSLOM_DEFAULT))

        def pick(values: list[list[float]]) -> float:
            return values[position][column]
    else:
        msg = f'no {protocol} protocol for {method}'
        raise ValueError(msg)
    graphs = planted_graphs()
    rows = []
    for cell in data['cells']:
        if cell['suite'] != suite or cell['method'] != method or (method == 'OSLOM' and cell['depth'] != depth):
            continue
        graph = graphs[cell['stem']]
        rows.append(
            WeightMapGraph(
                suite=suite,
                method=method,
                stem=cell['stem'],
                realisation=int(cell['realisation']),
                mu=cell['mu'],
                weight_mu=float(cell['weight_mu']),
                channel=cell['channel'],
                communities=cell['communities'],
                planted_overlap_pct=float(cell['planted_overlap_pct']),
                unweighted=pick(cell['unweighted']),
                weighted=pick(cell['weighted']),
                contrast=float(graph.weight_contrast),  # ty: ignore[invalid-argument-type]
                realised_mu=graph.realised_mu,
                realised_weight_mu=float(graph.realised_weight_mu),  # ty: ignore[invalid-argument-type]
                seeds=int(cell['seeds']),
            )
        )
    if not rows:
        msg = f'no {method} graphs of the {suite} suite at {depth} in {WEIGHT_MAP}'
        raise MissingResultError(msg)
    return rows


@dataclass(frozen=True)
class WeightMapCell:
    """A combination of weight contrast and mixing, over its overlap levels and realizations."""

    weight_mu: float
    mu: float | None
    channel: str
    communities: str
    graphs: int
    # means over its graphs
    contrast: float
    realised_mu: float
    realised_weight_mu: float
    unweighted: float
    weighted: float
    gain: float
    # graphs with the weighted configuration strictly the more accurate
    weighted_better: int

    @property
    def nominal_contrast(self) -> float:
        """Return the contrast set by the construction, an internal weight of 2(1 - w) against an external one of 2w."""
        return (1 - self.weight_mu) / self.weight_mu


def weight_map(
    suite: str = 'map',
    method: str = 'OSLOM',
    depth: str = WEIGHT_MAP_DEPTH,
    measure: str = 'accuracy',
    protocol: str = 'oracle',
) -> list[WeightMapCell]:
    """Return a suite's combinations of contrast and mixing, from the strongest contrast and then by mixing."""
    groups: dict[tuple, list[WeightMapGraph]] = {}
    for graph in weight_map_graphs(suite, method, depth, measure, protocol):
        groups.setdefault((graph.weight_mu, graph.mu or 0.0, graph.channel, graph.communities), []).append(graph)
    return [
        WeightMapCell(
            weight_mu=members[0].weight_mu,
            mu=members[0].mu,
            channel=members[0].channel,
            communities=members[0].communities,
            graphs=len(members),
            contrast=fmean(g.contrast for g in members),
            realised_mu=fmean(g.realised_mu for g in members),
            realised_weight_mu=fmean(g.realised_weight_mu for g in members),
            unweighted=fmean(g.unweighted for g in members),
            weighted=fmean(g.weighted for g in members),
            gain=fmean(g.gain for g in members),
            weighted_better=sum(g.weighted > g.unweighted for g in members),
        )
        for _, members in sorted(groups.items())
    ]


def weighted_ahead(**reading: str) -> set[tuple[float, float]]:
    """Return the contrast suite's (weight_mu, mu) points at which the weighted configuration is the more accurate."""
    # every entry of the contrast suite carries a mixing parameter, and only the weights-only suite's is None
    return cast(
        'set[tuple[float, float]]', {(cell.weight_mu, cell.mu) for cell in weight_map(**reading) if cell.gain < 0}
    )
