"""Implementation of agreement between covers over repeated runs, and uncertainty over seeds."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from coverchecks.metrics.covers import Cover, node_universe
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi


def pairwise_stability(
    covers: Sequence[Cover],
    metric: str = 'omega',
) -> tuple[float, float]:
    """Measure run-to-run stability of a stochastic algorithm across repeated covers.

    Arguments:
        covers: List of covers (community ID -> list of node IDs), one per run
        metric: 'omega' for :func:`omega_index`, or 'onmi' or 'onmi_max' for :func:`overlapping_nmi`

    Returns:
        Tuple of (minimum, mean) score over all pairs of runs, (1.0, 1.0) for a single run.

    """
    if len(covers) < 2:  # noqa: PLR2004
        _pair_scorer(metric)
        return 1.0, 1.0
    values = [value for _, _, value in pairwise_agreements(covers, metric)]
    return float(np.min(values)), float(np.mean(values))


def _pair_scorer(metric: str) -> Callable[..., float]:
    """Return the agreement function for a stability metric name, or raise on an unknown one."""
    scorers: dict[str, Callable[..., float]] = {
        'omega': omega_index,
        'onmi': lambda a, b, nodes=None: overlapping_nmi(a, b, variant='lfk', nodes=nodes),
        'onmi_max': lambda a, b, nodes=None: overlapping_nmi(a, b, variant='max', nodes=nodes),
    }
    if metric not in scorers:
        msg = f'metric must be one of {sorted(scorers)}, got {metric!r}'
        raise ValueError(msg)
    return scorers[metric]


def pairwise_agreements(
    covers: Sequence[Cover],
    metric: str = 'omega',
) -> list[tuple[int, int, float]]:
    """Return the agreement between every pair of runs, not only its mean and minimum.

    Arguments:
        covers: One cover per run, community ID -> node IDs.
        metric: 'omega', 'onmi' (LFK), or 'onmi_max'.

    Returns:
        ``(i, j, value)`` for every ``i < j``, where i and j index `covers`, each pair scored over
        the union of all the covers' nodes.

    """
    score = _pair_scorer(metric)
    # one universe for every pair
    nodes = node_universe(*covers)
    return [
        (i, j, float(score(covers[i], covers[j], nodes=nodes)))
        for i in range(len(covers))
        for j in range(i + 1, len(covers))
    ]


@dataclass(frozen=True)
class SeedAgreement:
    """Mean pairwise agreement between seeds, with uncertainty from resampling seeds rather than pairs."""

    mean: float
    minimum: float
    maximum: float
    n_seeds: int
    # leave-one-seed-out jackknife standard error of the mean
    # None below three seeds
    jackknife_se: float | None
    # percentile bootstrap interval over seeds drawn with replacement
    # None below three seeds
    low: float | None
    high: float | None


def seed_agreement_interval(
    pairs: Sequence[tuple[int, int, float]],
    n_seeds: int,
    *,
    level: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> SeedAgreement:
    """Summarize pairwise agreements, with a jackknife error and a seed-bootstrap interval.

    A resample draws `n_seeds` seed indices with replacement and averages the agreement over every
    pair of *distinct* drawn seeds, and the jackknife leaves out one seed at a time.

    Arguments:
        pairs: ``(i, j, value)`` returned by :func:`pairwise_agreements`, seeds indexed from 0.
        n_seeds: The number of seeds the pairs were drawn from.
        level: Coverage of the bootstrap interval.
        resamples: Bootstrap resamples.
        seed: Seed of the bootstrap draw.

    Returns:
        A :class:`SeedAgreement`. Below three seeds only the point figures are defined.

    Raises:
        ValueError: if no pairs are given or a pair indexes a seed outside `n_seeds`.

    """
    if not pairs:
        msg = 'no pairs to summarize'
        raise ValueError(msg)
    table = np.full((n_seeds, n_seeds), np.nan)
    for i, j, value in pairs:
        if not (0 <= i < n_seeds and 0 <= j < n_seeds):
            msg = f'pair ({i}, {j}) indexes a seed outside 0..{n_seeds - 1}'
            raise ValueError(msg)
        table[i, j] = table[j, i] = value
    values = np.array([value for _, _, value in pairs])
    mean, minimum, maximum = float(values.mean()), float(values.min()), float(values.max())

    if n_seeds < 3:  # noqa: PLR2004
        return SeedAgreement(mean, minimum, maximum, n_seeds, None, None, None)

    def _mean_over(indices: np.ndarray) -> float:
        sub = table[np.ix_(indices, indices)]
        same = indices[:, None] == indices[None, :]
        sub = np.where(same, np.nan, sub)
        rows, cols = np.triu_indices(len(indices), k=1)
        chosen = sub[rows, cols]
        chosen = chosen[~np.isnan(chosen)]
        return float(chosen.mean()) if chosen.size else float('nan')

    leave_out = np.array(
        [
            float(np.nanmean(np.delete(np.delete(table, k, axis=0), k, axis=1)[np.triu_indices(n_seeds - 1, k=1)]))
            for k in range(n_seeds)
        ]
    )
    jackknife_se = float(np.sqrt((n_seeds - 1) / n_seeds * np.sum((leave_out - leave_out.mean()) ** 2)))

    rng = np.random.default_rng(seed)
    draws = np.array([_mean_over(rng.integers(0, n_seeds, size=n_seeds)) for _ in range(resamples)])
    draws = draws[~np.isnan(draws)]
    tail = (1.0 - level) / 2.0
    low, high = (float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))) if draws.size else (None, None)
    return SeedAgreement(mean, minimum, maximum, n_seeds, jackknife_se, low, high)
