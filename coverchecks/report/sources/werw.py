"""Module for reading WERW-Kpath pre-weighting, the inertness of OSLOM's settings, and the replication study."""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean, median
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    CONTROL_ARM,
    DETECTABLE_MU,
    PRODUCERS,
    MissingResultError,
    run,
    setting_points,
)

# mixing ranges
WERW_STRATA: tuple[tuple[str, Any], ...] = (
    ('all', lambda _mu: True),
    ('mu >= 0.5', lambda mu: mu >= DETECTABLE_MU),
    ('mu = 0.6', lambda mu: mu == 0.6),  # noqa: PLR2004
)
WERW_REPLICATION_DIR = 'c10_undir'
WERW_REPLICATION_SENTINEL = f'{WERW_REPLICATION_DIR}/werw_g2_b1_k20_B_mu60.json'
PRODUCERS[WERW_REPLICATION_SENTINEL] = (
    'sbatch configs/realdata/SUBMIT_werw_replication.sh   # 144 jobs, writes runs/c10_undir/'
)
WERW_REPLICATION_ARMS: tuple[str, ...] = ('none', 'constant', 'werw', 'werw_u')
WERW_DIRECTED_DIR = 'c10'
WERW_DIRECTED_SENTINEL = f'{WERW_DIRECTED_DIR}/werw_g2_b1_k20_B_mu60.json'
PRODUCERS[WERW_DIRECTED_SENTINEL] = (
    'the first run in `runs/c10/` (`oslom_dir`), superseded by `runs/c10_undir/`; not re-run'
)
PRODUCERS['omega_terms.json'] = 'python scripts/eval_omega_terms.py --workers 8'


@dataclass(frozen=True)
class WerwArm:
    """An edge pre-weighting configuration, paired against the unweighted control."""

    arm: str
    pairs: int
    mean_delta: float
    median_delta: float
    wins: int
    losses: int
    # the same mean, restricted to the graphs where the technique was reported to help
    mean_delta_hard: float
    # the mean number of communities returned, and the control's, None in a record that lacks them
    communities: float | None = None
    communities_control: float | None = None


@dataclass(frozen=True)
class UnitWeightArm:
    """Unit weights through OSLOM's weighted configuration at the transfer study's settings.

    `by_mu` maps a mixing range to its paired record: `pairs`, `mean_delta`, `median_delta`, `wins`, `losses`, and
    the mean `communities_*` and `overlap_pct_*` of the two configurations (`unit` and `control`).
    """

    arm: WerwArm
    by_mu: dict[str, dict[str, float]]
    # the rows of the rerun control equal to the study's own, which must be all of them or the producer refuses
    control_rows_equal: int


@dataclass(frozen=True)
class Inertness:
    """The spread of accuracy along one parameter axis, averaged over every other axis."""

    suite: str
    axis: str
    levels: int
    low: float
    high: float
    spread: float


def werw_arms() -> list[WerwArm]:
    """Return every edge pre-weighting configuration, in order from the worst.

    Returns:
        One :class:`WerwArm` per configuration.

    Raises:
        MissingResultError: if the configuration record has not been produced.

    """
    return [WerwArm(**row) for row in run('oslom_configuration.json')['werw_arms']]


def unit_weight_arm() -> UnitWeightArm:
    """Return the transfer study's unit-weight configuration.

    Raises:
        MissingResultError: if the configuration record lacks the unit-weight configuration.

    """
    payload = run('oslom_configuration.json')
    if 'unit_weight_arm' not in payload:
        msg = f'oslom_configuration.json has no unit_weight_arm block; re-run: {PRODUCERS["oslom_configuration.json"]}'
        raise MissingResultError(msg)
    record = payload['unit_weight_arm']
    fields = {field.name for field in dataclasses.fields(WerwArm)}
    return UnitWeightArm(
        arm=WerwArm(**{k: v for k, v in record.items() if k in fields}),
        by_mu=record['by_mu'],
        control_rows_equal=record['control_rows_equal_to_the_study'],
    )


def inertness() -> list[Inertness]:
    """Return the parameter spread on each suite and axis.

    Returns:
        One :class:`Inertness` per suite and axis, in recorded order.

    Raises:
        MissingResultError: if the configuration record has not been produced.

    """
    # over ten realizations of each suite, or the first realization's inside :func:`first_realisation`
    key = 'inertness' if core._FIRST_REALISATION else 'inertness_replicated'  # noqa: SLF001
    return [
        Inertness(suite=suite, **row) for suite, rows in run('oslom_configuration.json')[key].items() for row in rows
    ]


@dataclass(frozen=True)
class WerwCell:
    """A WERW configuration against the control, paired on (graph, threshold, coverage), over one mixing range."""

    arm: str
    stratum: str
    pairs: int
    mean_delta: float
    median_delta: float
    wins: int
    losses: int


def werw_by_mu() -> list[WerwCell]:
    """Return every WERW configuration's paired difference from the control in each range of :data:`WERW_STRATA`."""
    points = [p for p in setting_points('lfr-om2', control_only=False) if p.method == 'OSLOM']
    key = lambda p: (p.stem, p.setting)  # noqa: E731
    control = {key(p): p for p in points if p.arm == CONTROL_ARM}
    cells = []
    for arm in sorted({p.arm for p in points} - {CONTROL_ARM}):
        for stratum, keep in WERW_STRATA:
            deltas = [p.accuracy - control[key(p)].accuracy for p in points if p.arm == arm and keep(p.mu)]
            cells.append(
                WerwCell(
                    arm=arm,
                    stratum=stratum,
                    pairs=len(deltas),
                    mean_delta=fmean(deltas),
                    median_delta=median(deltas),
                    wins=sum(1 for d in deltas if d > 0),
                    losses=sum(1 for d in deltas if d < 0),
                )
            )
    return cells


@dataclass(frozen=True)
class WerwReplicationRow:
    """The graphs at a mixing parameter, with each configuration's mean NMI and its significant gains and losses."""

    mu: float
    graphs: int
    realised_mu: float
    # by configuration, the mean over graphs of the mean over seeds of Danon et al.'s NMI
    nmi: dict[str, float]
    # by weighted configuration, graphs gaining and losing significantly against `none`, and WERW-Kpath against constant
    # significance is De Meo et al.'s test, a t-test over the ten paired runs at p < 0.001
    versus_none: dict[str, tuple[int, int]]
    werw_versus_constant: tuple[int, int]


def werw_replication(*, directed: bool = False) -> list[WerwReplicationRow]:
    """Pool the WERW replication's records by mixing parameter.

    Arguments:
        directed: read the run through the directed binary (:data:`WERW_DIRECTED_DIR`).

    Raises:
        MissingResultError: if the directory is absent.
        ValueError: if a record ran through another binary, or a mixing parameter's records differ in size.

    """
    name, sentinel = (
        (WERW_DIRECTED_DIR, WERW_DIRECTED_SENTINEL) if directed else (WERW_REPLICATION_DIR, WERW_REPLICATION_SENTINEL)
    )
    directory = core.RUNS / name
    paths = sorted(directory.glob('werw_*.json'))
    if not paths:
        run(sentinel)
    by_mu: dict[float, list[dict[str, Any]]] = defaultdict(list)
    summaries: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for path in paths:
        payload = run(f'{name}/{path.name}')
        for record in payload['records']:
            binary = record.get('oslom_binary') or 'oslom_dir'
            if binary != ('oslom_dir' if directed else 'oslom_undir'):
                msg = f'{path.name}: a record ran through {binary}'
                raise ValueError(msg)
            by_mu[float(record['mu'])].append(record)
        for mu, summary in payload['summary'].items():
            summaries[float(mu)].append(summary)
    rows = []
    for mu in sorted(by_mu):
        records = by_mu[mu]
        cell_summaries = summaries[mu]
        count = lambda key, field, cells=cell_summaries: sum(s[key][field] for s in cells)  # noqa: E731
        rows.append(
            WerwReplicationRow(
                mu=mu,
                graphs=len(records),
                realised_mu=fmean(float(r['stats']['realised_mu']) for r in records),
                nmi={
                    arm: fmean(fmean(float(seed['nmi_danon']) for seed in r['arms'][arm]) for r in records)
                    for arm in WERW_REPLICATION_ARMS
                },
                versus_none={
                    arm: (count(f'{arm}_vs_none', 'significant_gains'), count(f'{arm}_vs_none', 'significant_losses'))
                    for arm in WERW_REPLICATION_ARMS[1:]
                },
                werw_versus_constant=(
                    count('werw_vs_constant', 'significant_gains'),
                    count('werw_vs_constant', 'significant_losses'),
                ),
            )
        )
    if len({row.graphs for row in rows}) != 1:
        msg = f'the mixing parameters hold different numbers of graphs: {[row.graphs for row in rows]}'
        raise ValueError(msg)
    return rows


def real_inertness() -> list[Inertness]:
    """Return OSLOM's parameter spread on the two real datasets with a reference."""
    payload = run('oslom_configuration.json')
    if 'inertness_real' not in payload:
        msg = f'oslom_configuration.json has no inertness_real block; re-run: {PRODUCERS["oslom_configuration.json"]}'
        raise MissingResultError(msg)
    return [Inertness(suite=corpus, **row) for corpus, rows in payload['inertness_real'].items() for row in rows]
