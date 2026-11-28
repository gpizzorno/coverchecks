"""Module for reading the margins at three, four, and five memberships per overlapping node."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING

from coverchecks.report.sources.comparison import realisation_of
from coverchecks.report.sources.core import BASELINE, MULTIPLICITY_SUITES, method_scores

if TYPE_CHECKING:
    from coverchecks.report.sources.core import Score

# the indices at which the Omega, ONMI, and F1 margins are recorded
MULTIPLICITY_INDICES: dict[str, str] = {'omega': 'gt_omega', 'onmi': 'gt_onmi_at_omega', 'f1': 'gt_f1_at_omega'}


@dataclass(frozen=True)
class MultiplicityCell:
    """A method's margin over the partition baseline at one membership cap and one planted-overlap level."""

    cap: int
    planted_overlap: float
    graphs: int
    # by index, the mean paired margin and the number of graphs on which it is positive
    margin: dict[str, float]
    positive: dict[str, int]
    # the realizations whose mean Omega margin is positive, and the number of realizations
    realisations_positive: int
    realisations: int
    # the parameter sets at this overlap level whose mean Omega margin is positive, and their number
    points_positive: int = 0
    points: int = 0


def multiplicity_margins(method: str = 'OSLOM', mu_max: float = 0.5) -> list[MultiplicityCell]:
    """Compare a method with the partition baseline as the membership cap rises from two to five.

    The comparison is paired graph by graph within a cap, over every realization, at mu <= `mu_max` and a planted
    overlap above zero. NMI_max and F1 are read at the setting Omega selects.
    """
    cells = []
    for cap, suite in MULTIPLICITY_SUITES.items():
        by_graph: dict[str, dict[str, Score]] = defaultdict(dict)
        for score in method_scores(suite, methods=(method, BASELINE)):
            by_graph[score.stem][score.method] = score
        for level in sorted({row[method].planted_overlap for row in by_graph.values() if method in row} - {0.0}):
            pairs = [
                (row[method], row[BASELINE])
                for row in by_graph.values()
                if method in row
                and BASELINE in row
                and row[method].planted_overlap == level
                and row[method].mu <= mu_max
            ]
            margins = {
                index: [getattr(a, field) - getattr(b, field) for a, b in pairs]
                for index, field in MULTIPLICITY_INDICES.items()
            }
            by_realisation: dict[int, list[float]] = defaultdict(list)
            by_point: dict[float, list[float]] = defaultdict(list)
            for (a, _), value in zip(pairs, margins['omega'], strict=True):
                by_realisation[realisation_of(a.stem)].append(value)
                by_point[a.mu].append(value)
            cells.append(
                MultiplicityCell(
                    cap=cap,
                    planted_overlap=level,
                    graphs=len(pairs),
                    margin={index: fmean(values) for index, values in margins.items()},
                    positive={index: sum(value > 0 for value in values) for index, values in margins.items()},
                    realisations_positive=sum(fmean(values) > 0 for values in by_realisation.values()),
                    realisations=len(by_realisation),
                    points_positive=sum(fmean(values) > 0 for values in by_point.values()),
                    points=len(by_point),
                )
            )
    return cells


def multiplicity_realised_mu(mu: float = 0.5) -> dict[int, float]:
    """Return the mean realized mixing of each cap's overlapping graphs at one requested mixing parameter."""
    realised = {}
    for cap, suite in MULTIPLICITY_SUITES.items():
        values = [
            s.realised_mu
            for s in method_scores(suite)
            if s.method == BASELINE and s.planted_overlap > 0 and abs(s.mu - mu) < 1e-9  # noqa: PLR2004
        ]
        realised[cap] = fmean(values)
    return realised


def multiplicity_margin_at(mu: float, level: float, method: str = 'OSLOM') -> dict[int, float]:
    """Return, for each cap, a method's mean Omega margin at one requested mixing parameter and overlap level."""
    margins = {}
    for cap, suite in MULTIPLICITY_SUITES.items():
        by_graph: dict[str, dict[str, Score]] = defaultdict(dict)
        for score in method_scores(suite, methods=(method, BASELINE)):
            by_graph[score.stem][score.method] = score
        margins[cap] = fmean(
            row[method].gt_omega - row[BASELINE].gt_omega
            for row in by_graph.values()
            if method in row
            and BASELINE in row
            and row[method].planted_overlap == level
            and abs(row[method].mu - mu) < 1e-9  # noqa: PLR2004
        )
    return margins
