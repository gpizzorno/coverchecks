"""Module for hub handling."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import PRODUCERS, SHAPE_ROWS, MissingResultError, run
from coverchecks.report.sources.corpus import METHOD_PRINTED
from coverchecks.report.sources.shapes import SHARED_SLPA_THRESHOLD

# the six hub-handling rules on the internal Enron graph at 20 seeds, one file per search depth
HUB_DEPTH_FILES: dict[str, str] = {
    '3/3': 'c6_hub_conditioning_r3h3.json',
    '5/5': 'c6_hub_conditioning_r5h5.json',
    '10/10': 'c6_hub_conditioning_r10h10.json',
    '10/50': 'c6_hub_conditioning_r10h50.json',
    '20/50': 'c6_hub_conditioning_r20h50.json',
}
# the depth the rules are tabulated at
HUB_REPORTED_DEPTH = '3/3'
HUB_SOURCES = (HUB_DEPTH_FILES[HUB_REPORTED_DEPTH],)
HUB_DEPTH_LADDER = ('3/3', '5/5', '10/50', '20/50')
HUB_DEPTH_SOURCES = tuple(HUB_DEPTH_FILES[depth] for depth in HUB_DEPTH_LADDER)
OSLOM_DEFAULT_DEPTH = (10, 50)
DEPTH_QUANTITIES: tuple[tuple[str, str, str, int], ...] = (
    ('\\(\\Omega\\)', 'stability_omega', 'omega', 3),
    ('Overlap \\%', 'overlap_pct', 'overlap_pct', 2),
    ('Very small communities \\%', 'debris_pct', 'debris_pct', 1),
    ('\\(Q_{ov}\\)', 'ov_modularity', 'ov_modularity', 3),
)
HUB_DEPTH_CONTROL = HUB_DEPTH_FILES['10/10']
HUB_DEPTH_REFERENCE = HUB_DEPTH_FILES['10/50']
DEPTH_CONTROL_FIELDS: tuple[str, ...] = (
    'k',
    'debris_pct',
    'overlap_pct',
    'hub_memberships',
    'stability_omega',
    'stability_onmi_max',
    'ov_modularity',
)
DEPTH_CONTROL_TOLERANCE = 1e-12
HUBS_REPORTED = 10
PRODUCERS['consensus_fallbacks.json'] = 'python scripts/eval_consensus_fallbacks.py --out runs/consensus_fallbacks.json'
# SLPA under its published post-processing, by dataset, weight view, and grouping
# `components` applies connected-component grouping alone, and `published` adds nested-community removal
C16_FILES: dict[tuple[str, str, str], str] = {
    (corpus, weight, grouping): f'c16/{stem}_slpa_{weight}_{grouping}.json'
    for corpus, stem in (('Advogato', 'advogato'), ('Enron (internal)', 'enron'))
    for weight in ('unweighted', 'weighted')
    for grouping in ('components', 'published')
}
_C16_SEEDS = ' '.join(str(seed) for seed in range(42, 62))

for (_corpus, _weight, _grouping), _name in C16_FILES.items():
    _preset = 'advogato' if _corpus == 'Advogato' else 'enron'
    _nested = ' --slpa-drop-nested' if _grouping == 'published' else ''
    PRODUCERS[_name] = (
        f'python scripts/eval_diagnostics.py --preset {_preset} --arms {_weight}:slpa '
        f'--seeds {_C16_SEEDS} --slpa-grouping components{_nested} --keep-covers '
        f'--out runs/{_name}'
    )

for _stem, _preset in (('advogato', 'advogato'), ('enron', 'enron'), ('enron_full', 'enron-full')):
    for _short, _method in (('egosplit', 'ego_splitting'), ('cddawn', 'cd_dawn')):
        for _arm in ('unweighted', 'weighted'):
            PRODUCERS[f'c19/{_stem}_{_short}_{_arm}.json'] = (
                f'python scripts/eval_diagnostics.py --preset {_preset} --arms {_arm}:{_method} '
                f'--seeds {_C16_SEEDS} --keep-covers --out runs/c19/{_stem}_{_short}_{_arm}.json'
            )

for _name in HUB_DEPTH_FILES.values():
    PRODUCERS[_name] = 'python scripts/merge_hub_conditioning.py'


@dataclass(frozen=True)
class HubArm:
    """A rule for handling a connector hub, and the shape of the cover it produces."""

    arm: str
    k: float
    debris_pct: float
    overlap_pct: float
    # the number of communities the hub was placed in
    hub_memberships: float
    omega: float
    q_ov: float
    # a partition measure, undefined on these covers
    # None where the producer did not record it
    q_d: float | None = None
    n_seeds: int = 0
    # by quantity, the paired difference from the baseline at the same depth, as (difference, low, high)
    # empty for the baseline itself and for runs that recorded no pairs
    versus_baseline: dict[str, tuple[float, float, float]] = dataclasses.field(default_factory=dict)

    def resolved(self, quantity: str) -> int:
        """Return 1 or -1 where the bootstrap resolves the rule's difference from the baseline, and 0 where not."""
        _, low, high = self.versus_baseline[quantity]
        return 1 if low > 0 else -1 if high < 0 else 0


def _hub_arm(row: dict[str, Any]) -> HubArm:
    return HubArm(
        arm=row['arm'],
        k=float(row['k']),
        debris_pct=float(row['debris_pct']),
        overlap_pct=float(row['overlap_pct']),
        hub_memberships=float(row['hub_memberships']),
        omega=float(row['stability_omega']),
        q_ov=float(row['ov_modularity']),
        q_d=float(row['dq_modularity']) if 'dq_modularity' in row else None,
        n_seeds=int(row.get('n_seeds', 0)),
        versus_baseline={
            key: (value['difference'], value['low'], value['high'])
            for key, value in row.get('versus_baseline', {}).items()
        },
    )


def hub_arms(name: str | None = None) -> list[HubArm]:
    """Return every hub-handling rule measured on whichever dataset carries the table.

    Arguments:
        name: a result file, by default the first of :data:`HUB_SOURCES` that exists.

    Returns:
        One :class:`HubArm` per rule, in the order measured.

    Raises:
        MissingResultError: if no dataset has been measured.

    """
    name = name or next((n for n in HUB_SOURCES if (core.RUNS / n).exists()), HUB_SOURCES[-1])
    return [_hub_arm(row) for row in run(name)['hub_conditioning']]


def hub_first_seeds(depth: str, rule: str = 'hub removed') -> tuple[float, float]:
    """Return the stability of the baseline and of one rule over the first three seeds alone.

    The values are read from the per-pair records in `runs/c6/`.

    Raises:
        ValueError: if no file at `depth` holds the rule.

    """
    runs, higher = depth.split('/')
    stem = f'r{runs}h{higher}'
    first = {42, 43, 44}
    values = []
    for label in ('full graph (baseline)', rule):
        number = next(
            (
                i
                for i in range(1, 7)
                if run(f'c6/enron_hub_conditioning_{stem}_rule{i}.json')['hub_conditioning'][0]['arm'] == label
            ),
            None,
        )
        if number is None:
            msg = f'no file of runs/c6/ at depth {depth} holds the arm {label!r}'
            raise ValueError(msg)
        pairs = run(f'c6/enron_hub_conditioning_{stem}_rule{number}.json')['hub_conditioning'][0]['agreement_pairs']
        values.append(fmean(float(pair['omega']) for pair in pairs if set(pair['seeds']) <= first))
    return values[0], values[1]


@dataclass(frozen=True)
class PairingGain:
    """The gain in precision from pairing a comparison of two configurations run on the same graphs."""

    corpus: str
    subsamples: int
    settings: int
    # the median half-width of the interval on the difference, paired within each graph
    paired_ci: float
    # the same interval computed as though the two configurations were independent samples
    unpaired_ci: float
    # the settings whose difference clears its own interval, under each construction
    resolved_paired: int
    resolved_unpaired: int


def pairing_gain() -> PairingGain:
    """Return the measured cost of differencing aggregated means instead of pairing.

    The point estimate is the same under both constructions, so only the intervals differ.

    Returns:
        The summary of one shared parameter grid under both constructions.

    """
    payload = run('pairing_gain.json')
    return PairingGain(
        corpus=payload['corpus'],
        subsamples=int(payload['n_subsamples']),
        settings=int(payload['n_settings']),
        paired_ci=float(payload['paired_ci_median']),
        unpaired_ci=float(payload['unpaired_ci_median']),
        resolved_paired=int(payload['resolved_paired']),
        resolved_unpaired=int(payload['resolved_unpaired']),
    )


def _depth_label(payload: dict[str, Any]) -> str:
    """Name the search depth a hub-handling run was measured at.

    Arguments:
        payload: one hub-handling result.

    Returns:
        The depth as `-r`/`-hr`, e.g. ``'3/3'`` or ``'10/50'``.

    """
    if 'depth' in payload:
        return payload['depth']
    runs = payload.get('oslom_runs')
    # `--oslom-runs N` sets -r and -hr together, so a recorded 3 means 3/3
    # a run that recorded nothing took OSLOM's defaults
    lower, higher = OSLOM_DEFAULT_DEPTH if runs is None else (int(runs), int(payload.get('oslom_higher_runs') or runs))
    return f'{lower}/{higher}'


@dataclass(frozen=True)
class DepthEffect:
    """The effect of a rule on one quantity at one search depth, against the baseline at that depth."""

    depth: str
    # the quantity's name as printed, e.g. ``'\\(\\Omega\\)'``
    quantity: str
    # the decimal places the quantity is reported to
    places: int
    baseline: float
    rule: float
    # the paired difference, rule less baseline, with its 95 percent bootstrap interval over the shared seeds
    difference: float
    low: float
    high: float

    @property
    def direction(self) -> int:
        """Return 1 or -1 where the bootstrap resolves the difference, and 0 where it does not."""
        return 1 if self.low > 0 else -1 if self.high < 0 else 0


def hub_depths() -> tuple[str, ...]:
    """Return the search depths of the hub-handling ladder, from the shallowest."""
    return tuple(_depth_label(run(name)) for name in HUB_DEPTH_SOURCES)


def hub_depth_effects(rule: str = 'hub removed') -> list[DepthEffect]:
    """Return one rule against the baseline at every depth of the ladder, for each of :data:`DEPTH_QUANTITIES`.

    Raises:
        MissingResultError: if a depth holds no rule of that name.

    """
    effects = []
    for name in HUB_DEPTH_SOURCES:
        payload = run(name)
        rows = {row['arm']: row for row in payload['hub_conditioning']}
        if {'full graph (baseline)', rule} - set(rows):
            msg = f'{name} holds no arm named {rule!r} beside the baseline; the depths pair arms by name.'
            raise MissingResultError(msg)
        baseline, chosen = rows['full graph (baseline)'], rows[rule]
        for quantity, key, versus, places in DEPTH_QUANTITIES:
            paired = chosen['versus_baseline'][versus]
            effects.append(
                DepthEffect(
                    depth=_depth_label(payload),
                    quantity=quantity,
                    places=places,
                    baseline=float(baseline[key]),
                    rule=float(chosen[key]),
                    difference=float(paired['difference']),
                    low=float(paired['low']),
                    high=float(paired['high']),
                )
            )
    return effects


def depth_directions(rule: str = 'hub removed') -> dict[str, set[int]]:
    """Return the directions in which the rule moves each quantity across the ladder, with 0 for an unresolved depth."""
    directions: dict[str, set[int]] = {}
    for effect in hub_depth_effects(rule):
        directions.setdefault(effect.quantity, set()).add(effect.direction)
    return directions


@dataclass(frozen=True)
class DepthControl:
    """The change in the covers when only the higher-level run count changes."""

    # the depth the control was run at, as `-r`/`-hr`, e.g. ``'10/10'``
    control_depth: str
    # the depth it is compared against, e.g. ``'10/50'``
    reference_depth: str
    # the rules compared, the same in both runs and in the same order
    arms: int
    # the quantities compared per rule, ``len(DEPTH_CONTROL_FIELDS)``
    fields: int
    # the values that differ between the two runs by more than :data:`DEPTH_CONTROL_TOLERANCE`
    differing: int
    # the largest absolute difference between two values
    largest: float = 0.0
    # whether every seed's recorded shape (k, very small communities, overlap, and hub placement) is identical
    seeds_identical: bool = False

    @property
    def cells(self) -> int:
        """Return the total number of quantities compared."""
        return self.arms * self.fields

    @property
    def inert(self) -> bool:
        """Return whether the higher-level run count moved nothing at all."""
        return self.differing == 0


def higher_level_depth_control() -> DepthControl:
    """Compare the hub-handling rules at 10/10 against the same rules at 10/50.

    Returns:
        A :class:`DepthControl` over every rule and every recorded quantity.

    Raises:
        MissingResultError: if either run is absent, if the control is not marked complete, or
            if the two do not hold the same rules in the same order.

    """
    control, reference = run(HUB_DEPTH_CONTROL), run(HUB_DEPTH_REFERENCE)
    # a run killed at the wall clock leaves a valid file holding a prefix of its rules
    if not control.get('complete'):
        msg = (
            f'{HUB_DEPTH_CONTROL} is not marked complete, so it holds a prefix of a run that '
            'was killed. A partial file compared for a null result would agree with anything '
            f'it does not contain. Re-run it: {PRODUCERS[HUB_DEPTH_CONTROL]}'
        )
        raise MissingResultError(msg)
    rows = [payload['hub_conditioning'] for payload in (control, reference)]
    if [row['arm'] for row in rows[0]] != [row['arm'] for row in rows[1]]:
        msg = (
            f'{HUB_DEPTH_CONTROL} and {HUB_DEPTH_REFERENCE} hold different arms. The control '
            'pairs them positionally, so a renamed or reordered arm would be reported as a '
            'difference caused by the search depth.'
        )
        raise MissingResultError(msg)
    gaps = [
        abs(float(a[key]) - float(b[key]))
        for a, b in zip(rows[0], rows[1], strict=True)
        for key in DEPTH_CONTROL_FIELDS
    ]
    shape = ('k', 'debris_pct', 'overlap_pct', 'hub_memberships')
    seeds_identical = all(
        [{key: seed[key] for key in shape} for seed in a.get('per_seed', [])]
        == [{key: seed[key] for key in shape} for seed in b.get('per_seed', [])]
        and a.get('per_seed')
        for a, b in zip(rows[0], rows[1], strict=True)
    )
    return DepthControl(
        control_depth=_depth_label(control),
        reference_depth=_depth_label(reference),
        arms=len(rows[0]),
        fields=len(DEPTH_CONTROL_FIELDS),
        differing=sum(gap > DEPTH_CONTROL_TOLERANCE for gap in gaps),
        largest=max(gaps),
        seeds_identical=bool(seeds_identical),
    )


@dataclass(frozen=True)
class Hub:
    """The placement of a high-degree node by one method configuration."""

    corpus: str
    method: str
    arm: str
    node: str
    degree: int
    memberships: int
    # the size of the largest community holding the node, or 0 when it was left unplaced
    largest: int
    community_sizes: tuple[int, ...]
    # the labels of the communities in `community_sizes`, largest first, and empty for rows that do not record them
    community_ids: tuple[str, ...]


def hub_placements(corpus: str = 'Enron (internal)') -> list[Hub]:
    """Return every configuration's placement of the highest-degree nodes on one dataset.

    Arguments:
        corpus: a value of :data:`SHAPE_ROWS`.

    Returns:
        One :class:`Hub` per configuration and node, in the order the diagnostics recorded them.

    Raises:
        ValueError: if `corpus` names no measured graph.
        MissingResultError: if the diagnostics have not been produced.

    """
    wanted = [key for key, name in SHAPE_ROWS.items() if name == corpus]
    if not wanted:
        listed = ', '.join(dict.fromkeys(SHAPE_ROWS.values()))
        msg = f'unknown corpus {corpus!r}; choose from {listed}'
        raise ValueError(msg)

    hubs: list[Hub] = []
    for name, graph in wanted:
        if not (core.RUNS / name).exists():  # a partial run of the diagnostics reports the configurations it has
            continue
        for row in run(name):
            if row['graph'] != graph:
                continue
            if row['method'] == 'slpa' and row['threshold'] != SHARED_SLPA_THRESHOLD:
                continue
            for hub in row['hubs']:
                sizes = tuple(int(size) for size in hub['community_sizes'])
                hubs.append(
                    Hub(
                        corpus=corpus,
                        method=METHOD_PRINTED.get(row['method'], row['method'].upper()),
                        arm=row['arm'],
                        node=hub['node'],
                        degree=int(hub['degree']),
                        memberships=int(hub['n_memberships']),
                        largest=sizes[0] if sizes else 0,
                        community_sizes=sizes,
                        community_ids=tuple(hub.get('community_ids', ())),
                    ),
                )
    return hubs


def hubs_sharing_one_community(hubs: list[Hub]) -> tuple[int, int] | None:
    """Return how many of a configuration's hubs sit in a single community, and that community's size.

    Communities are matched by label, never by size. `None` means that nothing was recorded, and it must
    not be read as `(0, 0)`.

    Arguments:
        hubs: the placements of one configuration, as :func:`hub_placements` returns them.

    Returns:
        The largest number of hubs sharing one community and that community's size, `(0, 0)` when
        no community holds more than one hub, or `None` when the configuration carries no labels.

    """
    if not any(hub.community_ids for hub in hubs if hub.memberships):
        return None
    counts: dict[str, tuple[int, int]] = {}
    for hub in hubs:
        for label, size in zip(hub.community_ids, hub.community_sizes, strict=False):
            held, _ = counts.get(label, (0, size))
            counts[label] = (held + 1, size)
    if not counts:
        return (0, 0)
    label = max(counts, key=lambda key: counts[key][0])
    shared, size = counts[label]
    return (shared, size) if shared > 1 else (0, 0)


def unplaced_hub_count(corpus: str = 'Enron (internal)') -> int:
    """Return how many hub placements were left unplaced, summed over every configuration on one dataset.

    Arguments:
        corpus: a value of :data:`SHAPE_ROWS`.

    Returns:
        The total number of unplaced hubs across the dataset's configurations.

    Raises:
        ValueError: if `corpus` names no measured graph.
        MissingResultError: if the diagnostics have not been produced.

    """
    wanted = [key for key, name in SHAPE_ROWS.items() if name == corpus]
    if not wanted:
        listed = ', '.join(dict.fromkeys(SHAPE_ROWS.values()))
        msg = f'unknown corpus {corpus!r}; choose from {listed}'
        raise ValueError(msg)
    return sum(
        int(row['unplaced_hubs'])
        for name, graph in wanted
        if (core.RUNS / name).exists()  # a partial run of the diagnostics reports the configurations it has
        for row in run(name)
        if row['graph'] == graph and not (row['method'] == 'slpa' and row['threshold'] != SHARED_SLPA_THRESHOLD)
    )


@dataclass(frozen=True)
class PairingRobustness:
    """The checks of whether the settings the paired interval resolves survive correction and replicate."""

    resolved: int
    settings: int
    expected_by_chance: float
    min_p: float
    holm: int
    benjamini_hochberg: int
    # by other metric, the number of the resolved settings it resolves and the number that share the sign
    metrics: dict[str, dict[str, int]]
    # by held-out subsample, the number of the resolved settings that remain resolved
    held_out: dict[str, int]


def pairing_robustness() -> PairingRobustness:
    """Read the multiple-comparison and replication checks of the pairing demonstration."""
    payload = run('pairing_gain.json')
    if 'corrected' not in payload:
        msg = f'pairing_gain.json predates the correction checks; re-run: {PRODUCERS["pairing_gain.json"]}'
        raise MissingResultError(msg)
    robustness = payload['robustness']
    return PairingRobustness(
        resolved=int(payload['resolved_paired']),
        settings=int(payload['n_settings']),
        expected_by_chance=float(payload['expected_by_chance']),
        min_p=float(payload['min_p']),
        holm=int(payload['corrected']['holm']),
        benjamini_hochberg=int(payload['corrected']['benjamini_hochberg']),
        metrics=robustness['metrics'],
        held_out={row['held_out']: int(row['resolved_of_these']) for row in robustness['held_out']},
    )
