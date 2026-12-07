"""Module for reading the share of the planted overlap detected and recovered by each method."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import Any, cast

from coverchecks.report.sources.core import (
    BASELINE,
    DETECTABLE_MU,
    PRODUCERS,
    STABILITY_STRATA,
    _realised_mu,
    mixing_parameter,
    run,
)

# one file per planted family, written by `scripts/eval_overlap_recovery.py`
RECOVERY_SUITES: dict[str, str] = {
    'lfr-om2': 'overlap_recovery.json',
    'lfr-om3': 'overlap_recovery_om3.json',
    'sbm': 'overlap_recovery_sbm.json',
}
RECOVERY_QUANTITIES = (
    'detected_overlap_pct',
    'node_precision',
    'node_recall',
    'membership_precision',
    'membership_recall',
)
# how a method's settings are read for recovery
RECOVERY_READINGS = ('best', 'mean')
# the 1,000-node suites with planted overlap, keyed by cap as in :data:`MULTIPLICITY_SUITES`, or as 'sbm'
SELECTED_RECOVERY_SUITES: dict[str, str] = {
    'om2': 'lfr-om2',
    'om3': 'lfr-om3',
    'om4': 'lfr-om4',
    'om5': 'lfr-om5',
    'sbm': 'sbm',
}
# the methods measured
SELECTED_RECOVERY_METHODS: dict[str, str] = {
    'OSLOM': 'oslom',
    'SLPA': 'slpa',
    'ego-splitting': 'egosplitting',
    'CD-DAWN': 'cddawn',
    'CPMd': 'cpmd',
    'link communities': 'linkcomm',
    'CoDA': 'coda',
    BASELINE: 'leiden',
}
# the quantities printed by `tab:recovery-methods` for every method
METHOD_RECOVERY_QUANTITIES = (
    'detected_overlap_pct',
    'node_precision',
    'node_recall',
    'membership_precision_overlapping',
    'membership_recall_overlapping',
)


for _suite, _name in RECOVERY_SUITES.items():
    PRODUCERS[_name] = f'python scripts/eval_overlap_recovery.py --suite {_suite}'


@dataclass(frozen=True)
class RecoveryCell:
    """The share of the planted overlap detected and recovered by a method, over one mixing range and overlap level."""

    suite: str
    method: str
    reading: str
    stratum: str
    planted_overlap: float
    graphs: int
    # means over graphs of :data:`RECOVERY_QUANTITIES`, None where undefined on every graph
    values: dict[str, float | None]


def _read_setting(rows: list[dict[str, Any]], reading: str) -> dict[str, float | None]:
    if reading == 'best':
        top = max(row['gt_omega'] for row in rows)
        rows = [row for row in rows if row['gt_omega'] == top]
    elif reading != 'mean':
        msg = f'unknown reading {reading!r}. Choose from {RECOVERY_READINGS}'
        raise ValueError(msg)
    out: dict[str, float | None] = {}
    for quantity in RECOVERY_QUANTITIES:
        values = [row[quantity] for row in rows if row[quantity] is not None]
        out[quantity] = fmean(values) if values else None
    return out


def overlap_recovery(suite: str = 'lfr-om2', reading: str = 'best') -> list[RecoveryCell]:
    """Return each method's detected overlap with the precision and recall of what it detected.

    Returns:
        One entry per (method, mixing range, planted overlap), methods in name order.

    Raises:
        ValueError: for a family other than the two-membership LFR suite, the only one with a pooled file.

    """
    if suite != 'lfr-om2':
        msg = f'{suite}: only lfr-om2 has a pooled recovery file. The others were deleted as unread'
        raise ValueError(msg)
    realised = _realised_mu()
    graphs = run(RECOVERY_SUITES[suite])['graphs']
    per_graph: dict[str, list[tuple[Any, dict[str, float | None]]]] = defaultdict(list)
    for graph in graphs:
        by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in graph['rows']:
            by_method[row['method']].append(row)
        for method, rows in by_method.items():
            per_graph[method].append((graph, _read_setting(rows, reading)))
    cells = []
    for method in sorted(per_graph):
        for stratum, keep in STABILITY_STRATA[1:]:
            for overlap in sorted({round(g['planted_overlap'], 6) for g, _ in per_graph[method]}):
                group = [
                    values
                    for g, values in per_graph[method]
                    if keep(mixing_parameter(float(g['mu']), realised.get(g['stem'], math.nan)))
                    and round(g['planted_overlap'], 6) == overlap
                ]
                if not group:
                    continue
                means: dict[str, float | None] = {}
                for quantity in RECOVERY_QUANTITIES:
                    present = cast('list[float]', [v[quantity] for v in group if v[quantity] is not None])
                    means[quantity] = fmean(present) if present else None
                cells.append(
                    RecoveryCell(
                        suite=suite,
                        method=method,
                        reading=reading,
                        stratum=stratum,
                        planted_overlap=overlap,
                        graphs=len(group),
                        values=means,
                    )
                )
    return cells


for _method, _slug in SELECTED_RECOVERY_METHODS.items():
    for _suite in SELECTED_RECOVERY_SUITES.values():
        PRODUCERS[f'recovery_selected_{_slug}_{_suite}_replicated.json'] = (
            f'python scripts/eval_collapse_methods.py --method {_method} --suite {_suite}-replicated --runs-dir runs '
            f'--selected-only --per-task 30 --element <k> --out-dir <dir> for each element k, then '
            f'python scripts/eval_collapse_methods.py --merge <dir> '
            f'--out runs/recovery_selected_{_slug}_{_suite}_replicated.json'
        )


@dataclass(frozen=True)
class SelectedRecovery:
    """A method's recovery of one graph's planted cover, at the setting selected by the matched protocol."""

    stem: str
    # the graph's mixing parameter, in the reading declared by :data:`MIXING`
    mixing: float
    planted_overlap: float
    # means over the method's seeds of :data:`RECOVERY_QUANTITIES` and of the membership pair on overlapping nodes
    # the recall is over nodes planted in several communities, the precision over nodes placed in several by the cover
    # None where undefined
    values: dict[str, float | None]


def selected_recovery(method: str, suite: str) -> list[SelectedRecovery]:
    """Read the recovery by one method's selected covers on one suite.

    Each community is matched to the community of the other cover that shares most of its members, so the matching
    is many-to-one.

    Arguments:
        method: a key of :data:`SELECTED_RECOVERY_METHODS`.
        suite: a key of :data:`SELECTED_RECOVERY_SUITES`, only 'om2' for methods other than OSLOM and the baseline.

    Returns:
        One record per graph, in the file's order.

    Raises:
        MissingResultError: if the file has not been produced.
        ValueError: if it is not a complete selected-setting file for `method`.

    """
    name = f'recovery_selected_{SELECTED_RECOVERY_METHODS[method]}_{SELECTED_RECOVERY_SUITES[suite]}_replicated.json'
    payload = run(name)
    if (
        payload['method'] != method
        or not payload['selected_only']
        or len(payload['graphs']) != payload['graphs_expected']
    ):
        msg = f'{name} is not a complete selected-setting file for {method}'
        raise ValueError(msg)
    realised = _realised_mu()
    return [
        SelectedRecovery(
            stem=g['stem'],
            mixing=mixing_parameter(float(g['mu']), realised.get(g['stem'], math.nan)),
            planted_overlap=float(g['planted_overlap']),
            values=dict(g['at_selected']['recovery']),
        )
        for g in payload['graphs']
    ]


@dataclass(frozen=True)
class MethodRecovery:
    """The planted overlap recovered by a method's selected covers, over a suite's overlap subset."""

    method: str
    graphs: int
    # the planted overlap levels spanned by the graphs, as percentages of nodes
    levels: tuple[float, ...]
    # the mean of each of :data:`METHOD_RECOVERY_QUANTITIES` over the graphs on which it is defined, or None
    values: dict[str, float | None]


def recovery_by_method(suite: str = 'om2') -> list[MethodRecovery]:
    """Average each method's recovery at its matched setting over a suite's overlap subset.

    The subset is the graphs with planted overlap at a mixing parameter of at most :data:`DETECTABLE_MU`
    (comparison paper, Section 5.1).

    Arguments:
        suite: a key of :data:`SELECTED_RECOVERY_SUITES`, with only 'om2' holding every method.

    Returns:
        One record per method of :data:`SELECTED_RECOVERY_METHODS`, in that order.

    """
    rows = []
    for method in SELECTED_RECOVERY_METHODS:
        records = [r for r in selected_recovery(method, suite) if r.mixing <= DETECTABLE_MU and r.planted_overlap > 0]
        values: dict[str, float | None] = {}
        for quantity in METHOD_RECOVERY_QUANTITIES:
            defined = cast('list[float]', [r.values[quantity] for r in records if r.values[quantity] is not None])
            values[quantity] = fmean(defined) if defined else None
        rows.append(
            MethodRecovery(
                method=method,
                graphs=len(records),
                levels=tuple(sorted({round(r.planted_overlap, 6) for r in records})),
                values=values,
            )
        )
    return rows
