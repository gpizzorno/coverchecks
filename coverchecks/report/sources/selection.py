"""Module for reading the gap between selection protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coverchecks.report.sources.core import (
    BASELINE,
    COMPARISON_SUITES,
    FIRST_REALISATION_SUITES,
    PRODUCERS,
    MissingResultError,
    method_scores,
)

if TYPE_CHECKING:
    from coverchecks.report.sources.core import Score

PRODUCERS['lfr_leiden_baseline.json'] = 'python scripts/eval_baselines.py --index index.json --out-prefix lfr_'
PRODUCERS['om3_leiden_baseline.json'] = 'python scripts/eval_baselines.py --index om3_index.json --out-prefix om3_'


@dataclass(frozen=True)
class Protocol:
    """The gain of a method on the whole suite from an unmatched selection protocol."""

    method: str
    # the mean number of single runs per graph
    runs: float
    matched: float
    unmatched: float
    inflation: float


def protocol_gap() -> list[Protocol]:
    """Score every method under both protocols on the whole planted suite.

    Returns:
        One :class:`Protocol` per method, ascending by inflation.

    Raises:
        MissingResultError: if the comparison has not been produced.

    """
    scores = method_scores()
    rows = []
    for method in sorted({s.method for s in scores}):
        mine = [s for s in scores if s.method == method]
        matched = sum(s.gt_omega for s in mine) / len(mine)
        unmatched = sum(s.gt_omega_lottery for s in mine) / len(mine)
        rows.append(
            Protocol(
                method=method,
                runs=sum(s.runs for s in mine) / len(mine),
                matched=matched,
                unmatched=unmatched,
                inflation=unmatched - matched,
            ),
        )
    return sorted(rows, key=lambda r: r.inflation)


def collapse(method: str) -> list[tuple[float, float, float]]:
    """Return the mean accuracy and the mean community count of a method at each mixing parameter.

    Arguments:
        method: the method to describe.

    Returns:
        `(mu, mean accuracy, mean k)` ascending by `mu`.

    Raises:
        ValueError: if the method was not scored.

    """
    scores = [s for s in method_scores(methods=(method,)) if s.method == method]
    if not scores:
        msg = f'{method} carries no scores in the method comparison'
        raise ValueError(msg)
    grouped: dict[float, list[Score]] = {}
    for score in scores:
        grouped.setdefault(score.mu, []).append(score)
    return [
        (mu, sum(s.gt_omega for s in group) / len(group), sum(s.k for s in group) / len(group))
        for mu, group in sorted(grouped.items())
    ]


@dataclass(frozen=True)
class SelectedCover:
    """The partition baseline's cover on a graph at the resolution selected by the matched protocol."""

    stem: str
    mu: float
    resolution: float
    # the mean over seeds of the community count at the selected resolution
    k: float
    planted_k: int
    gt_omega: float


def baseline_at_selection(suite: str = 'lfr-om2', mu: float | None = None) -> list[SelectedCover]:
    """Return the partition baseline's cover at its selected resolution on each graph.

    Its `k` is the community count at the selected resolution, unlike :attr:`Score.k`, which averages over the grid.

    Arguments:
        suite: a key of :data:`COMPARISON_SUITES` or :data:`FIRST_REALISATION_SUITES`.
        mu: keep only the graphs at this requested mixing parameter.

    Returns:
        One cover per graph, in the order of the comparison.

    Raises:
        MissingResultError: if the comparison does not record the selected setting.

    """
    covers = []
    for score in method_scores(suite):
        if score.method != BASELINE or (mu is not None and abs(score.mu - mu) > 1e-9):  # noqa: PLR2004
            continue
        if not score.selected_setting:
            producer = PRODUCERS[{**COMPARISON_SUITES, **FIRST_REALISATION_SUITES}[suite]]
            msg = f'{suite} predates the selected setting. Rerun {producer}'
            raise MissingResultError(msg)
        covers.append(
            SelectedCover(
                stem=score.stem,
                mu=score.mu,
                resolution=float(dict(score.selected_setting)['resolution']),
                k=score.k_selected,
                planted_k=int(score.planted_k),
                gt_omega=score.gt_omega,
            )
        )
    return covers


def planted_k_range(mu: float, suite: str = 'lfr-om2') -> tuple[float, float]:
    """Return the smallest and largest planted community count amongst the graphs at `mu`.

    Arguments:
        mu: a mixing parameter present in the suite.
        suite: a key of :data:`COMPARISON_SUITES`.

    Returns:
        The minimum and maximum planted community count.

    Raises:
        ValueError: if no graph in the suite has that mixing parameter.

    """
    planted = {s.stem: s.planted_k for s in method_scores(suite) if s.mu == mu}
    if not planted:
        msg = f'no graph in the suite has mu = {mu}'
        raise ValueError(msg)
    return min(planted.values()), max(planted.values())
