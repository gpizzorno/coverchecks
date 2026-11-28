"""Module for reading the reference-free diagnostics on the real graphs, the planted suites, and the weight families."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    ENRON_SETTING,
    PRODUCERS,
    WEIGHTED_BATTERY_EXTENDED,
    MissingResultError,
    planted_graphs,
    run,
)
from coverchecks.report.sources.shapes import cover_shapes
from coverchecks.report.sources.weights import weight_view

if TYPE_CHECKING:
    from coverchecks.report.sources.shapes import CoverShape


# diagnostic indices grouped by the instruments they read
BATTERY_INSTRUMENTS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ('stability', ('omega', 'onmi'), True),
    ('Q_ov', ('q_ov',), False),
    ('Q_dwo, own weights', ('q_dwo_w',), False),
    ('Q_dwo, unit weights', ('q_dwo_unit',), False),
)
# ways of counting the diagnostics
BATTERY_BOOKKEEPING: dict[str, tuple[str, ...]] = {
    'indices, as published': ('omega', 'onmi', 'q_ov', 'q_dwo_w'),
    'instruments, own-weight Q_dwo': ('stability', 'Q_ov', 'Q_dwo, own weights'),
    'instruments, unit-weight Q_dwo': ('stability', 'Q_ov', 'Q_dwo, unit weights'),
    'admissible instruments': tuple(name for name, _, ok in BATTERY_INSTRUMENTS if ok),
}
WEIGHTED_BATTERY = 'weighted_battery.json'
PRODUCERS[WEIGHTED_BATTERY] = 'python scripts/analyse_weighted_battery.py --workers 8'
PRODUCERS[WEIGHTED_BATTERY_EXTENDED] = 'python scripts/analyse_weighted_battery.py --extension --workers 8'
PLANTED_BATTERY_INDICES: tuple[str, ...] = ('omega', 'onmi', 'q_ov', 'q_dwo_w')
# weighted suite's graphs under three weight families
REALISTIC_BATTERY = 'realistic_battery.json'
PRODUCERS[REALISTIC_BATTERY] = 'python scripts/analyse_realistic_battery.py --workers 8'
# weight families
WEIGHT_FAMILIES: tuple[str, ...] = ('power law', 'Enron', 'Advogato')
_REALISTIC_CACHE: dict[tuple[str, int], list[ControlledPair]] = {}
OWN_WEIGHT_GAIN_READINGS: dict[str, Callable[[ControlledPair], bool]] = {
    'constant weights give less than half the gain': lambda p: p.gain('constant') < p.gain('weighted') / 2,
    'constant weights give less than 0.03': lambda p: p.gain('constant') < 0.03,  # noqa: PLR2004
    'constant weights give no gain': lambda p: p.gain('constant') <= 0,
    "the gain exceeds the constant weights' by Enron's": lambda p: p.gain('weighted') - p.gain('constant')
    >= enron_stability_gain(),
    'and the permutations lower stability on average': lambda p: p.gain('constant') < p.gain('weighted') / 2
    and p.gain('permuted') < 0,
    'and every permutation lowers stability': lambda p: p.gain('constant') < 0.03  # noqa: PLR2004
    and max(p.permuted_omega) < p.unweighted['omega'],  # ty: ignore[unsupported-operator]
}


@dataclass(frozen=True)
class BatteryCount:
    """The diagnostics' count for each of a dataset's two OSLOM weight configurations."""

    corpus: str
    bookkeeping: str
    # the votes for each configuration, and the instruments whose indices disagree
    weighted: int
    unweighted: int
    split: int


def _preferred(arms: dict[str, CoverShape], field: str) -> str:
    values = {arm: getattr(shape, field) for arm, shape in arms.items()}
    if any(v is None for v in values.values()):
        msg = f'{field} is not recorded for every arm'
        raise MissingResultError(msg)
    return max(values, key=values.get)  # ty: ignore[no-matching-overload]


def battery_counts() -> list[BatteryCount]:
    """Count the Enron diagnostics on point values under every bookkeeping of :data:`BATTERY_BOOKKEEPING`."""
    instruments = {name: fields for name, fields, _ in BATTERY_INSTRUMENTS}
    counts = []
    shapes = [s for s in cover_shapes() if s.method == 'OSLOM' and 'Enron' in s.corpus]
    for corpus in dict.fromkeys(s.corpus for s in shapes):
        arms = {s.arm: s for s in shapes if s.corpus == corpus}
        for bookkeeping, items in BATTERY_BOOKKEEPING.items():
            preferences = []
            for item in items:
                fields = instruments.get(item, (item,))
                preferred = {_preferred(arms, field) for field in fields}
                preferences.append(preferred.pop() if len(preferred) == 1 else 'split')
            counts.append(
                BatteryCount(
                    corpus=corpus,
                    bookkeeping=bookkeeping,
                    weighted=preferences.count('weighted'),
                    unweighted=preferences.count('unweighted'),
                    split=preferences.count('split'),
                )
            )
    return counts


@dataclass(frozen=True)
class PlantedPair:
    """A graph realization's two weight configurations at one setting."""

    method: str
    graph: str
    realisation: int
    mu: float
    planted_overlap_pct: float
    setting: tuple[tuple[str, float], ...]
    unweighted: dict[str, float | None]
    weighted: dict[str, float | None]
    seeds: int = 0

    def prefers_weighted(self, field: str) -> bool:
        """Return whether `field` rates the weighted configuration strictly higher."""
        return self.weighted[field] > self.unweighted[field]  # ty: ignore[unsupported-operator]

    @property
    def unweighted_more_accurate(self) -> bool:
        """Return whether the unweighted configuration is the more accurate, by Omega against the planted cover."""
        return self.unweighted['accuracy'] > self.weighted['accuracy']  # ty: ignore[unsupported-operator]

    @property
    def weighted_more_accurate(self) -> bool:
        """Return whether the weighted configuration is the more accurate."""
        return self.weighted['accuracy'] > self.unweighted['accuracy']  # ty: ignore[unsupported-operator]

    @property
    def weighted_coarser_and_less_overlapping(self) -> bool:
        """Return whether the weighted configuration resolves less of the graph and detects less overlap."""
        return (
            self.weighted['resolution'] < self.unweighted['resolution']  # ty: ignore[unsupported-operator]
            and self.weighted['overlap_pct'] < self.unweighted['overlap_pct']  # ty: ignore[unsupported-operator]
        )


def planted_battery(setting: dict[str, float] | None = ENRON_SETTING, method: str = 'OSLOM') -> list[PlantedPair]:
    """Return every pair of :data:`WEIGHTED_BATTERY` at one setting, or at every None setting."""
    data = run(WEIGHTED_BATTERY)
    fields = data['fields']
    pairs = []
    for cell in data['cells']:
        if cell['method'] != method or (setting is not None and cell['setting'] != setting):
            continue
        pairs.append(
            PlantedPair(
                method=cell['method'],
                graph=cell['graph'],
                realisation=int(cell['realisation']),
                mu=float(cell['mu']),
                planted_overlap_pct=float(cell['planted_overlap_pct']),
                setting=tuple(sorted(cell['setting'].items())),
                unweighted=dict(zip(fields, cell['unweighted'], strict=True)),
                weighted=dict(zip(fields, cell['weighted'], strict=True)),
                seeds=int(cell['seeds']),
            )
        )
    if not pairs:
        msg = f'no {method} cells at {setting} in {WEIGHTED_BATTERY}'
        raise MissingResultError(msg)
    return pairs


@dataclass(frozen=True)
class PlantedBatteryRow:
    """The diagnostics on a slice of the weighted suite, counted in graph realizations."""

    # planted overlap in percent
    planted_overlap_pct: float | None
    graphs: int
    unweighted_better: int
    weighted_better: int
    # graphs where the unweighted configuration is the more accurate and the weighted one coarser and less overlapping
    coarser: int
    # index -> graphs on which it prefers the weighted configuration, amongst those on which the unweighted one is the
    # more accurate (`against`) and amongst those on which the weighted one is (`with_accuracy`)
    against: dict[str, int]
    with_accuracy: dict[str, int]
    # verdict -> graphs on which the four indices prefer the weighted configuration by majority, the unweighted one, or
    # split two against two, amongst those on which the unweighted configuration is the more accurate
    verdict: dict[str, int]


def planted_battery_rows(pairs: list[PlantedPair] | None = None) -> list[PlantedBatteryRow]:
    """Count the diagnostics on each level of planted overlap and on every graph, at Enron's setting by default."""
    pairs = planted_battery() if pairs is None else pairs
    levels = sorted({pair.planted_overlap_pct for pair in pairs})
    rows = []
    for level in [*levels, None]:
        group = [pair for pair in pairs if level is None or pair.planted_overlap_pct == level]
        worse = [pair for pair in group if pair.unweighted_more_accurate]
        better = [pair for pair in group if pair.weighted_more_accurate]
        verdict = {'weighted': 0, 'unweighted': 0, 'split': 0}
        for pair in worse:
            for_weighted = sum(pair.prefers_weighted(index) for index in PLANTED_BATTERY_INDICES)
            against = sum(pair.unweighted[index] > pair.weighted[index] for index in PLANTED_BATTERY_INDICES)  # ty: ignore[unsupported-operator]
            verdict['weighted' if for_weighted > against else 'unweighted' if against > for_weighted else 'split'] += 1
        rows.append(
            PlantedBatteryRow(
                planted_overlap_pct=level,
                graphs=len(group),
                unweighted_better=len(worse),
                weighted_better=len(better),
                coarser=sum(pair.weighted_coarser_and_less_overlapping for pair in worse),
                against={
                    index: sum(pair.prefers_weighted(index) for pair in worse) for index in PLANTED_BATTERY_INDICES
                },
                with_accuracy={
                    index: sum(pair.prefers_weighted(index) for pair in better) for index in PLANTED_BATTERY_INDICES
                },
                verdict=verdict,
            )
        )
    return rows


def planted_battery_shares() -> dict[str, tuple[float, float]]:
    """Return each index's range of the percentage of pairs on which it prefers a less accurate weighted configuration."""
    shares: dict[str, list[float]] = {index: [] for index in PLANTED_BATTERY_INDICES}
    for depth in (3.0, 10.0):
        enron = {**ENRON_SETTING, 'runs': depth, 'higher_runs': 3.0 if depth == 3.0 else 50.0}  # noqa: PLR2004
        every = [pair for pair in planted_battery(None) if dict(pair.setting)['runs'] == depth]
        for pairs in (planted_battery(enron), every):
            worse = [pair for pair in pairs if pair.unweighted_more_accurate]
            for index in PLANTED_BATTERY_INDICES:
                shares[index].append(100 * sum(pair.prefers_weighted(index) for pair in worse) / len(worse))
    return {index: (min(values), max(values)) for index, values in shares.items()}


def stability_calibration(index: str = 'omega', gap: float = 0.10) -> tuple[int, int]:
    """Count the pairs whose agreement gap favours the more accurate configuration, and all pairs with a gap of `gap`."""
    pairs = [
        pair
        for pair in planted_battery(None)
        if pair.unweighted['accuracy'] != pair.weighted['accuracy']
        and abs(pair.weighted[index] - pair.unweighted[index]) >= gap  # ty: ignore[unsupported-operator]
    ]
    right = sum(pair.prefers_weighted(index) == pair.weighted_more_accurate for pair in pairs)
    return right, len(pairs)


@dataclass(frozen=True)
class ControlledPair(PlantedPair):
    """A planted pair with the controls of the weighted code path, constant weights and five permutations."""

    family: str = ''
    # `weight_mu`, the tilt of the weights towards the planted communities, where 0.5 carries no signal
    tilt: float = 0.0
    constant: dict[str, float | None] | None = None
    # the mean over the five permutations, and each permutation's Omega
    permuted: dict[str, float | None] | None = None
    permuted_omega: tuple[float, ...] = ()

    @property
    def stem(self) -> str:
        """Return the graph's stem in `planted_graphs.json`, with its realization prefix."""
        return self.graph if self.realisation == 0 else f'r{self.realisation:02d}_{self.graph}'

    def gain(self, arm: str, field: str = 'omega') -> float:
        """Return `field` on `arm` (`weighted`, `constant`, or `permuted`) minus its value on the unweighted one."""
        return getattr(self, arm)[field] - self.unweighted[field]


def _realistic_pairs() -> list[ControlledPair]:
    """Return every OSLOM and Leiden pair of the three weight families."""
    path = core.RUNS / REALISTIC_BATTERY
    if not path.exists():
        run(REALISTIC_BATTERY)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _REALISTIC_CACHE:
        data = run(REALISTIC_BATTERY)
        paired, control = data['paired_fields'], data['control_fields']
        pairs = []
        for sweep in data['sweeps']:
            keys = data['setting_keys'][sweep['method']]
            for setting, unweighted, weighted, constant, permuted, permuted_omega in sweep['cells']:
                pairs.append(
                    ControlledPair(
                        method=sweep['method'],
                        graph=sweep['graph'],
                        realisation=int(sweep['realisation']),
                        mu=float(sweep['mu']),
                        planted_overlap_pct=float(sweep['planted_overlap_pct']),
                        setting=tuple(sorted(zip(keys, setting, strict=True))),
                        unweighted=dict(zip(paired, unweighted, strict=True)),
                        weighted=dict(zip(paired, weighted, strict=True)),
                        seeds=int(sweep['seeds']),
                        family=sweep['family'],
                        tilt=float(sweep['tilt']),
                        constant=dict(zip(control, constant, strict=True)),
                        permuted=dict(zip(control, permuted, strict=True)),
                        permuted_omega=tuple(permuted_omega),
                    )
                )
        _REALISTIC_CACHE.clear()
        _REALISTIC_CACHE[key] = pairs
    return _REALISTIC_CACHE[key]


def realistic_battery(
    family: str | None = None,
    tilt: float | None = None,
    setting: dict[str, float] | None = ENRON_SETTING,
    method: str = 'OSLOM',
) -> list[ControlledPair]:
    """Return the pairs of a weight family and tilt at one setting."""
    wanted = None if setting is None else tuple(sorted(setting.items()))
    pairs = [
        pair
        for pair in _realistic_pairs()
        if pair.method == method
        and (family is None or pair.family == family)
        and (tilt is None or pair.tilt == tilt)
        and (wanted is None or pair.setting == wanted)
    ]
    if not pairs:
        msg = f'no {method} cells for {family} at tilt {tilt} and {setting} in {REALISTIC_BATTERY}'
        raise MissingResultError(msg)
    return pairs


def enron_stability_gain() -> float:
    """Return Enron's paired Omega gain from OSLOM's weights at 3/3."""
    return weight_view('Enron (internal)', 'oslom', 'real').versus_unweighted['omega'][0]  # ty: ignore[not-subscriptable]


@dataclass(frozen=True)
class WeightFamilyRow:
    """The diagnostics on a kind of planted weight at one tilt."""

    family: str
    tilt: float
    # range of the realized internal-to-external weight contrast over the family's graphs
    contrast: tuple[float, float]
    graphs: int
    unweighted_better: int
    weighted_better: int
    # mean accuracy (Omega) gained by withholding the weights
    gain: float
    # index -> graphs on which it prefers the weighted configuration, amongst those on which the unweighted one is the
    # more accurate
    against: dict[str, int]
    # over every setting at both depths, the pairs whose configurations differ in accuracy, those on which the weighted
    # one is the more stable by at least Enron's gain, and those of these on which it is also the more accurate
    # `code_path` counts the gains of which constant weights alone give at least half
    cells: int
    stability_gains: int
    stability_gains_right: int
    code_path: int
    # mean change in Omega from the unweighted configuration, under the graph's, constant, and permuted weights
    stability_change: dict[str, float]
    # mean detected overlap in percent, by configuration, with `permuted` the mean over the five permutations
    overlap: dict[str, float]


def weight_family_rows() -> list[WeightFamilyRow]:
    """Count the diagnostics and their controls on each weight family and tilt."""
    contrasts = {stem: graph.weight_contrast for stem, graph in planted_graphs().items()}
    threshold = enron_stability_gain()
    rows = []
    for family in WEIGHT_FAMILIES:
        for tilt in sorted({pair.tilt for pair in _realistic_pairs() if pair.family == family}):
            at = realistic_battery(family, tilt)
            every = [
                pair
                for pair in realistic_battery(family, tilt, None)
                if pair.unweighted['accuracy'] != pair.weighted['accuracy']
            ]
            gains = [pair for pair in every if pair.gain('weighted') >= threshold]
            worse = [pair for pair in at if pair.unweighted_more_accurate]
            graph_contrasts = [contrasts[pair.stem] for pair in at]
            if None in graph_contrasts:
                msg = f'{family} {tilt}: a graph has no recorded weight contrast in planted_graphs.json'
                raise ValueError(msg)
            rows.append(
                WeightFamilyRow(
                    family=family,
                    tilt=tilt,
                    contrast=(min(graph_contrasts), max(graph_contrasts)),  # ty: ignore[invalid-argument-type]
                    graphs=len(at),
                    unweighted_better=len(worse),
                    weighted_better=sum(p.weighted_more_accurate for p in at),
                    gain=fmean(-pair.gain('weighted', 'accuracy') for pair in at),
                    against={
                        index: sum(pair.prefers_weighted(index) for pair in worse) for index in PLANTED_BATTERY_INDICES
                    },
                    cells=len(every),
                    stability_gains=len(gains),
                    stability_gains_right=sum(pair.weighted_more_accurate for pair in gains),
                    code_path=sum(pair.gain('constant') >= pair.gain('weighted') / 2 for pair in gains),
                    stability_change={
                        arm: fmean(pair.gain(arm) for pair in at) for arm in ('weighted', 'constant', 'permuted')
                    },
                    overlap={
                        arm: fmean(getattr(pair, arm)['overlap_pct'] for pair in at)
                        for arm in ('unweighted', 'weighted', 'constant', 'permuted')
                    },
                )
            )
    return rows


def own_weight_gains(reading: str = next(iter(OWN_WEIGHT_GAIN_READINGS))) -> dict[str, tuple[int, int]]:
    """Count, for each weight family, the stability gains like Enron's that the code path does not produce.

    A pair counts when its configurations differ in accuracy, the weighted configuration gains at least Enron's
    stability from the graph's own weights, and `reading` says the code path does not produce the gain. Each family maps
    to the count over every setting at both depths, and to the number of those pairs on which the weighted configuration
    is also the more accurate.
    """
    rule = OWN_WEIGHT_GAIN_READINGS[reading]
    threshold = enron_stability_gain()
    counts = {}
    for family in WEIGHT_FAMILIES:
        gains = [
            pair
            for pair in realistic_battery(family, None, None)
            if pair.unweighted['accuracy'] != pair.weighted['accuracy']
            and pair.gain('weighted') >= threshold
            and rule(pair)
        ]
        counts[family] = (len(gains), sum(pair.weighted_more_accurate for pair in gains))
    return counts
