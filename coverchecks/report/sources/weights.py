"""Module for reading the weight views given to a method, the permuted-weight controls, and realized weight mixing."""

from __future__ import annotations

import math
from dataclasses import dataclass

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    PLANTED_FAMILIES,
    MissingResultError,
    planted_graphs,
    run,
    weight_arms,
)

# the five permutations run for each weighted configuration
PERMUTATION_VIEWS = ('perm1', 'perm2', 'perm3', 'perm4', 'perm5')
PERMUTATION_CORPORA: dict[str, str] = {'advogato': 'Advogato', 'enron': 'Enron (internal)'}


@dataclass(frozen=True)
class WeightView:
    """A real-data configuration under one weight view and search depth, from `runs/c3/`.

    A weighted configuration's `view` is the graph's own weights (`real`), a permutation of them across edges
    (`perm1`-`perm5`), or every weight set to one (`constant`). The unweighted configuration runs once.
    """

    corpus: str
    method: str
    arm: str
    view: str
    # OSLOM's `-r`/`-hr`, '3/3' or '10/50', and None for SLPA
    depth: str | None
    n_seeds: int
    k: float
    k_above_floor: float
    debris_pct: float
    overlap_pct: float
    omega: float
    omega_interval: tuple[float, float]
    # True where Omega was estimated by sampling node pairs
    omega_sampled: bool
    onmi_max: float
    onmi_max_interval: tuple[float, float]
    q_ov: float
    q_dwo_w: float
    q_dwo_unit: float
    # by index, the difference from the unweighted configuration of the same dataset, method, and depth
    # with its 95 percent interval from a paired seed bootstrap, and None for the unweighted configuration itself
    versus_unweighted: dict[str, tuple[float, float, float]] | None


def weight_views() -> list[WeightView]:
    """Return every real-data configuration in summary, with its paired difference from the unweighted configuration."""
    views = []
    for row in run('c3_controls.json'):
        versus = row.get('versus_unweighted')
        views.append(
            WeightView(
                corpus=row['corpus'],
                method=row['method'],
                arm=row['arm'],
                view=row['view'],
                depth=row['depth'],
                n_seeds=int(row['n_seeds']),
                k=float(row['k']),
                k_above_floor=float(row['k_above_floor']),
                debris_pct=float(row['debris_pct']),
                overlap_pct=float(row['overlap_pct']),
                omega=float(row['omega']),
                omega_interval=(float(row['omega_low']), float(row['omega_high'])),
                omega_sampled=bool(row['omega_sampled']),
                onmi_max=float(row['onmi_max']),
                onmi_max_interval=(float(row['onmi_max_low']), float(row['onmi_max_high'])),
                q_ov=float(row['q_ov']),
                q_dwo_w=float(row['q_dwo_w']),
                q_dwo_unit=float(row['q_dwo_unit']),
                versus_unweighted=None
                if versus is None
                else {
                    index: (float(d['difference']), float(d['low']), float(d['high'])) for index, d in versus.items()
                },
            )
        )
    return views


def weight_view(corpus: str, method: str, view: str, depth: str | None = '3/3', arm: str = 'weighted') -> WeightView:
    """Return a real-data configuration, ignoring `depth` for SLPA, which has none."""
    depth = None if method == 'slpa' else depth
    matches = [
        v for v in weight_views() if (v.corpus, v.method, v.arm, v.view, v.depth) == (corpus, method, arm, view, depth)
    ]
    if len(matches) != 1:
        msg = f'{len(matches)} arms in c3_controls.json for {(corpus, method, arm, view, depth)}'
        raise MissingResultError(msg)
    return matches[0]


@dataclass(frozen=True)
class PermutedWeights:
    """A weighted configuration under the graph's own weights, beside the same configuration under permuted weights.

    The permuted figures are means over the five permutations, with the range of their overlap.
    """

    method: str
    arm: str
    overlap_pct: float
    permuted_overlap_pct: float
    k: float
    permuted_k: float
    permuted_overlap_range: tuple[float, float] = (math.nan, math.nan)
    permutations: int = 0


@dataclass(frozen=True)
class PermutationRecovery:
    """The overlap of a method's unweighted, weighted, and permuted-weight configurations on one dataset."""

    corpus: str
    method: str
    # the configuration never given weights, the ceiling the other two are read against
    unweighted_pct: float
    # the weighted configuration under the graph's own weights
    weighted_pct: float
    # the weighted configuration under weights shuffled across edges, the mean over :data:`PERMUTATION_VIEWS`
    permuted_pct: float
    permutations: int

    @property
    def gap(self) -> float:
        """Return how far the weighted configuration sits below the unweighted one under the real weights."""
        return self.unweighted_pct - self.weighted_pct

    @property
    def recovered(self) -> float:
        """Return how far the permutation moves the weighted configuration back towards the unweighted one."""
        return self.permuted_pct - self.weighted_pct

    @property
    def recovered_fraction(self) -> float:
        """Return the share of the gap that the permutation gives back.

        The share is comparable across datasets and methods only where the gap has the same sign.
        """
        return self.recovered / self.gap


def permutation_recovery(corpus: str, depth: str = '3/3') -> list[PermutationRecovery]:
    """Read a dataset's weight-permutation control, at OSLOM's reported depth.

    Arguments:
        corpus: a key of :data:`PERMUTATION_CORPORA`.
        depth: OSLOM's search depth, which SLPA lacks.

    Returns:
        One row per method, by method.

    """
    name = PERMUTATION_CORPORA[corpus]
    rows = []
    for method in ('oslom', 'slpa'):
        permuted = [weight_view(name, method, view, depth).overlap_pct for view in PERMUTATION_VIEWS]
        rows.append(
            PermutationRecovery(
                corpus=corpus,
                method=method,
                unweighted_pct=weight_view(name, method, 'real', depth, arm='unweighted').overlap_pct,
                weighted_pct=weight_view(name, method, 'real', depth).overlap_pct,
                permuted_pct=sum(permuted) / len(permuted),
                permutations=len(permuted),
            )
        )
    return rows


def permuted_weights(corpus: str = 'Advogato', depth: str = '3/3') -> list[PermutedWeights]:
    """Pair each weighted configuration under the graph's own weights with the same one under permuted weights.

    Returns:
        One row per method, OSLOM first.

    Raises:
        MissingResultError: if the `runs/c3/` configurations have not been merged.

    """
    rows = []
    for method in ('oslom', 'slpa'):
        real = weight_view(corpus, method, 'real', depth)
        permuted = [weight_view(corpus, method, view, depth) for view in PERMUTATION_VIEWS]
        overlaps = [v.overlap_pct for v in permuted]
        rows.append(
            PermutedWeights(
                method=method,
                arm='weighted',
                overlap_pct=real.overlap_pct,
                permuted_overlap_pct=sum(overlaps) / len(overlaps),
                k=real.k,
                permuted_k=sum(v.k for v in permuted) / len(permuted),
                permuted_overlap_range=(min(overlaps), max(overlaps)),
                permutations=len(permuted),
            )
        )
    return rows


@dataclass(frozen=True)
class WeightChannel:
    """A graph of the weighted suite, with the mixing of each view of it and the score of each OSLOM configuration."""

    stem: str
    requested_mu: float
    realised_mu: float
    # the generator's contrast parameter, 0.3 on every graph
    weight_mu: float
    # the external share of total edge weight, measured on the graph
    realised_weight_mu: float
    # mean internal weight over mean external weight
    weight_contrast: float
    planted_overlap: float
    # OSLOM's matched-protocol accuracy with the weights withheld, and with them passed
    unweighted: float
    weighted: float

    @property
    def weight_advantage(self) -> float:
        """Return how much less mixed the weighted view is than the topology, as realized mu minus the weight share."""
        return self.realised_mu - self.realised_weight_mu


def weight_channels() -> list[WeightChannel]:
    """Return every graph of the weighted suite with both mixings, the weight contrast, and both configurations.

    Raises:
        MissingResultError: if the planted index or the weighted sweep has not been produced.

    """
    from fnmatch import fnmatch  # noqa: PLC0415

    base, replicates = PLANTED_FAMILIES['weighted']
    graphs = [
        g
        for g in planted_graphs().values()
        if g.index == base or (not core._FIRST_REALISATION and fnmatch(g.index, replicates))  # noqa: SLF001
    ]
    arms = {(a.arm, a.stem): a.gt_omega for a in weight_arms()}
    return sorted(
        (
            WeightChannel(
                stem=g.stem,
                requested_mu=g.requested_mu,
                realised_mu=g.realised_mu,
                weight_mu=float(g.weight_mu),  # ty: ignore[invalid-argument-type]
                realised_weight_mu=float(g.realised_weight_mu),  # ty: ignore[invalid-argument-type]
                weight_contrast=float(g.weight_contrast),  # ty: ignore[invalid-argument-type]
                planted_overlap=g.overlap_pct,
                unweighted=arms['unweighted', g.stem],
                weighted=arms['weighted', g.stem],
            )
            for g in graphs
        ),
        key=lambda w: (w.requested_mu, w.planted_overlap),
    )
