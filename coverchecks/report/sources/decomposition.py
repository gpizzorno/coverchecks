"""Module for reading Q_ov's damping, membership recovery, the response to very small communities, and Omega's terms."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean

from coverchecks.report.sources.core import (
    BASELINE,
    DETECTABLE_MU,
    MULTIPLICITY_SUITES,
    PRODUCERS,
    STABILITY_STRATA,
    _realised_mu,
    method_scores,
    mixing_parameter,
    run,
)

RECOVERY_SCOPES: dict[str, Callable[[float], bool]] = {
    'detectable': lambda mu: mu <= DETECTABLE_MU,
    'floor': lambda mu: mu >= 0.75,  # noqa: PLR2004
    'all': lambda _mu: True,
}
PLANTED_STATISTICS = (
    'communities',
    'pair_share',
    'community_share',
    'mean_jaccard',
    'internal_share',
    'second_shared_per_community',
)
PRODUCERS['collapse_rules.json'] = 'python scripts/eval_collapse_rules.py --workers 8'
PRODUCERS['sampled_omega_calibration.json'] = 'python scripts/calibrate_sampled_omega.py --workers 6'


@dataclass(frozen=True)
class Damping:
    """The peak of each measure on a graph's merge ladder, and the damping in force there.

    Q_ov and Q_d are the same expression on a partition, differing only in whether the null
    term is damped by `abar_c^2`.
    """

    stem: str
    true_k: int
    peak_q_ov: int
    peak_q_d: int
    ratio_at_truth: float
    ratio_at_peak: float


def damping() -> list[Damping]:
    """Read the damping comparison, one row per partition graph.

    Returns:
        Rows in the order the graphs were measured.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    return [
        Damping(
            stem=row['stem'],
            true_k=row['true_k'],
            peak_q_ov=row['peak_Q_ov']['k'],
            peak_q_d=row['peak_Q_d']['k'],
            ratio_at_truth=row['truth_null_ratio'],
            ratio_at_peak=row['peak_Q_ov']['null_ratio'],
        )
        for row in run('damping.json')['graphs']
    ]


@dataclass(frozen=True)
class MembershipRecovery:
    """The memberships a method gives the nodes that carry a planted number of memberships."""

    suite: str
    # the planted memberships of the nodes in this group
    planted: int
    # the mean number of communities the method placed them in
    held: float
    # the same for the partition baseline, 1.0 by construction
    baseline_held: float
    # the share of the memberships beyond the first that were recovered, None where there are none
    recovered: float | None
    agreement: float
    baseline_agreement: float
    nodes: int


def _decomposition_summary(scope: str) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Return the node-weighted means of the decomposition's per-graph rows over `scope`."""
    keep = RECOVERY_SCOPES[scope]
    mixing = {
        (f'om{cap}', score.stem): score.mixing
        for cap, suite in MULTIPLICITY_SUITES.items()
        for score in method_scores(suite)
        if score.method == BASELINE
    }
    sums: dict[tuple[str, str, str], list[float]] = {}
    for row in run('margin_decomposition.json')['rows']:
        if not keep(mixing[row['suite'], row['stem']]):
            continue
        for key, nodes in row.items():
            if not key.startswith('nodes_m') or not nodes:
                continue
            group = key.removeprefix('nodes_')
            total = sums.setdefault((row['suite'], group, row['method']), [0.0, 0.0, 0.0])
            total[0] += row[f'memberships_{group}'] * nodes
            total[1] += row[f'agreement_{group}'] * nodes
            total[2] += nodes
    summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for (suite, group, method), (memberships, agreement, nodes) in sums.items():
        summary.setdefault(suite, {}).setdefault(group, {})[method] = {
            'memberships': memberships / nodes,
            'agreement': agreement / nodes,
            'nodes': nodes,
        }
    return summary


def membership_recovery(method: str = 'OSLOM', scope: str = 'detectable') -> list[MembershipRecovery]:
    """Read the per-membership decomposition, one row per suite and planted count.

    Arguments:
        method: the method to report, beside the partition baseline.
        scope: a key of :data:`RECOVERY_SCOPES`, the graphs the means are taken over.

    Returns:
        Rows ordered by suite then planted membership count.

    Raises:
        MissingResultError: if the decomposition has not been produced.

    """
    summary = _decomposition_summary(scope)
    rows = []
    for suite in sorted(summary):
        for group in sorted(summary[suite], key=lambda g: int(g.removeprefix('m'))):
            entry = summary[suite][group]
            if method not in entry or BASELINE not in entry:
                continue
            planted = int(group.removeprefix('m'))
            held = entry[method]['memberships']
            rows.append(
                MembershipRecovery(
                    suite=suite,
                    planted=planted,
                    held=held,
                    baseline_held=entry[BASELINE]['memberships'],
                    recovered=(held - 1) / (planted - 1) if planted > 1 else None,
                    agreement=entry[method]['agreement'],
                    baseline_agreement=entry[BASELINE]['agreement'],
                    nodes=int(entry[method]['nodes']),
                ),
            )
    return rows


@dataclass(frozen=True)
class IndexDebris:
    """The response of the two agreement indices to very small communities at an operating point."""

    # the share of the fixed communities reshuffled between the configurations, which is the disagreement retained
    scramble: float
    # the mean index at the first rung and at the last
    omega_first: float
    omega_last: float
    nmi_first: float
    nmi_last: float
    # the mean share of very small communities at the last rung, in percent
    debris_pct: float
    # graphs on which Omega falls while NMI_max rises, out of `graphs`
    opposite: int
    graphs: int


def index_debris(arm: str = 'shared') -> list[IndexDebris]:
    """Read the family of covers with added very small communities, one row per operating point.

    Arguments:
        arm: ``'shared'`` for two configurations that share the added communities, or ``'reference'`` for a cover scored
            against a planted one.

    Returns:
        One :class:`IndexDebris` per scramble level for ``'shared'``, or a single row for
        ``'reference'``, which has no operating point to sweep.

    Raises:
        MissingResultError: if the family has not been measured.
        KeyError: if `arm` is neither of the two measured configurations.

    """
    payload = run('index_debris.json')
    rows = {0.0: payload['reference']} if arm == 'reference' else {float(k): v for k, v in payload[arm].items()}
    return [
        IndexDebris(
            scramble=level,
            omega_first=row['omega_first'],
            omega_last=row['omega_last'],
            nmi_first=row['nmi_first'],
            nmi_last=row['nmi_last'],
            debris_pct=row['debris_pct_last'],
            opposite=row['graphs_opposite'],
            graphs=row['graphs'],
        )
        for level, row in sorted(rows.items())
    ]


@dataclass(frozen=True)
class OmegaTermsCell:
    """Omega's terms for the winner and the baseline on a family and overlap level, and the planted cover's."""

    suite: str
    planted_overlap: float
    graphs: int
    # the mean over graphs of each method's observed and expected agreement with the planted cover
    observed: dict[str, float]
    expected: dict[str, float]
    # the winner's paired margin over the baseline under Omega, and in observed agreement alone
    omega_margin: float
    observed_margin: float
    planted: dict[str, float]


def omega_terms_cells(suite: str = 'lfr-om2', stratum: str = 'detectable') -> list[OmegaTermsCell]:
    """Return Omega split into its terms at each planted-overlap level.

    The planted-cover statistics are averaged over the same mixing range's graphs.
    """
    keep = dict(STABILITY_STRATA)[stratum]
    graphs = run('omega_terms.json')['suites'][suite]
    realised = _realised_mu()
    cells = []
    for overlap in sorted({float(g['planted_overlap']) for g in graphs}):
        group = [
            g
            for g in graphs
            if float(g['planted_overlap']) == overlap
            and keep(mixing_parameter(float(g['mu']), realised.get(g['stem'], math.nan)))
        ]
        if not group:
            continue
        methods = {'OSLOM': 'oslom', BASELINE: 'leiden'}
        cells.append(
            OmegaTermsCell(
                suite=suite,
                planted_overlap=overlap,
                graphs=len(group),
                observed={m: fmean(g[k]['observed'] for g in group) for m, k in methods.items()},
                expected={m: fmean(g[k]['expected'] for g in group) for m, k in methods.items()},
                omega_margin=fmean(g['oslom']['omega'] - g['leiden']['omega'] for g in group),
                observed_margin=fmean(g['oslom']['observed'] - g['leiden']['observed'] for g in group),
                planted={key: fmean(float(g['planted'][key]) for g in group) for key in PLANTED_STATISTICS},
            )
        )
    return cells


@dataclass(frozen=True)
class OmegaByMoments:
    """Exact Omega by moments on the `c3_` sampled configurations, and its check against the enumerated ones."""

    # the configurations scored by moments, by the file each was written to
    arms: dict[str, float]
    # enumerated configurations and seed pairs, re-scored by moments, and how many came out identical
    checked_arms: int
    checked_pairs: int
    identical: int


def omega_by_moments() -> OmegaByMoments:
    """Return the exact scoring of the `c3_` sampled configurations."""
    data = run('c3_omega_exact.json')
    checked = data['checked']
    return OmegaByMoments(
        arms={arm['file']: float(arm['omega_mean']) for arm in data['arms']},
        checked_arms=int(checked['arms']),
        checked_pairs=int(checked['pairs']),
        identical=int(checked['identical']),
    )


@dataclass(frozen=True)
class SamplingCalibration:
    """The behaviour of the sampled Omega estimator's intervals against the exact index."""

    pairs: int
    intervals: int
    covered: int
    # the mean and standard deviation of (estimate - exact) / the interval's standard error
    z_mean: float
    z_sd: float
    # the largest standard deviation of the estimate over one pair's draws
    largest_sd: float
    # the smallest such standard deviation
    smallest_sd: float = math.nan
    # the largest distance between one pair's mean estimate and its exact value
    largest_bias: float = math.nan
    # the independent draws per pair of covers
    draws: int = 0


def sampled_omega_calibration() -> SamplingCalibration:
    """Read the calibration of the sampled Omega estimator on the Enron OSLOM covers."""
    from statistics import stdev  # noqa: PLC0415

    payload = run('sampled_omega_calibration.json')
    z = [e['z'] for pair in payload['pairs'] for e in pair['estimates']]
    return SamplingCalibration(
        pairs=len(payload['pairs']),
        intervals=int(payload['intervals']),
        covered=int(payload['covered']),
        z_mean=fmean(z),
        z_sd=stdev(z),
        largest_sd=max(stdev(e['omega'] for e in pair['estimates']) for pair in payload['pairs']),
        smallest_sd=min(stdev(e['omega'] for e in pair['estimates']) for pair in payload['pairs']),
        largest_bias=max(
            abs(fmean(e['omega'] for e in pair['estimates']) - pair['exact']) for pair in payload['pairs']
        ),
        draws=int(payload['draws']),
    )
