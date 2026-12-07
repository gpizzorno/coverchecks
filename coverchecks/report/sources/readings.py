"""Module for reading each comparison under every index."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

from coverchecks.report.sources.comparison import SUBSETS, Comparison, compare_subsets
from coverchecks.report.sources.core import BASELINE, SELECTION_PROTOCOLS, method_scores

# the five readings of the accuracy results
INDEX_READINGS: tuple[tuple[str, str], ...] = (
    ('omega', 'omega'),
    ('onmi', 'omega'),
    ('onmi', 'own'),
    ('f1', 'omega'),
    ('f1', 'own'),
)
# method found the most accurate by the comparison paper
WINNER = 'OSLOM'
# threshold of "near zero" for the tie at the bottom
NEAR_ZERO = 0.05


@dataclass(frozen=True)
class IndexReading:
    """A reading of the comparison paper's Table 3, Figure 1, and competence boundary under one index and selection."""

    index: str
    selection: str
    # for each subset of :data:`SUBSETS`, every method and the baseline, best first
    rankings: dict[str, tuple[str, ...]]
    # the winner against the baseline on each subset
    winner: dict[str, Comparison]
    # the mean score by method and requested mixing parameter, over the graphs at that mixing parameter
    by_mu: dict[str, dict[float, float]]
    protocol: str = 'oracle'

    @property
    def crossing_mu(self) -> float | None:
        """Return the first mixing parameter at which the winner's mean falls below the baseline's."""
        for mu in sorted(self.by_mu[BASELINE]):
            if self.by_mu[WINNER][mu] < self.by_mu[BASELINE][mu]:
                return mu
        return None

    @property
    def floor(self) -> dict[str, float]:
        """Return each method's mean at the highest mixing parameter."""
        top = max(self.by_mu[BASELINE])
        return {method: scores[top] for method, scores in self.by_mu.items()}


def index_readings(suite: str = 'lfr-om2') -> list[IndexReading]:
    """Read the ranking, the winner's margins, and the boundary under every index."""
    return [_reading(suite, index, selection) for index, selection in INDEX_READINGS]


def protocol_readings(suite: str = 'lfr-om2') -> list[IndexReading]:
    """Read the same statements under every selection protocol, on Omega."""
    return [_reading(suite, 'omega', 'omega', protocol) for protocol in SELECTION_PROTOCOLS]


def _reading(suite: str, index: str, selection: str, protocol: str = 'oracle') -> IndexReading:
    """Read the comparison paper's Table 3, Figure 1, and the boundary under one index, selection, and protocol."""
    scores = method_scores(suite)
    methods = sorted({s.method for s in scores})
    comparisons = {
        m: compare_subsets(m, index=index, selection=selection, suite=suite, protocol=protocol)
        for m in methods
        if m != BASELINE
    }
    rankings = {}
    for position, (subset, _) in enumerate(SUBSETS):
        means = {m: rows[position].score for m, rows in comparisons.items()}
        means[BASELINE] = comparisons[WINNER][position].baseline
        rankings[subset] = tuple(sorted(means, key=means.get, reverse=True))  # ty: ignore[no-matching-overload]
    by_mu: dict[str, dict[float, float]] = {}
    for method in methods:
        cells: dict[float, list[float]] = defaultdict(list)
        for score in scores:
            if score.method == method:
                cells[score.mu].append(score.accuracy(index, selection, protocol))
        by_mu[method] = {mu: fmean(values) for mu, values in sorted(cells.items())}
    return IndexReading(
        index=index,
        selection=selection,
        rankings=rankings,
        winner={row.subset: row for row in comparisons[WINNER]},
        by_mu=by_mu,
        protocol=protocol,
    )


@dataclass(frozen=True)
class StatementChange:
    """A statement of a paper's accuracy results."""

    statement: str
    index: str
    selection: str
    # the statement under the first reading (Omega, oracle protocol), then under this reading
    omega: str
    other: str
    protocol: str = 'oracle'

    @property
    def reading(self) -> str:
        """Return the reading's name, such as ``onmi at omega's setting``."""
        return f"{self.index} at {'omega' if self.selection == 'omega' else 'its own'}'s setting"

    @property
    def moves(self) -> bool:
        """Return whether the statement reads differently under this reading."""
        return self.omega != self.other


def index_statement_changes(suite: str = 'lfr-om2') -> list[StatementChange]:
    """Return every statement of the comparison paper's Table 3, Figure 1, and the boundary, across readings."""
    return _statement_changes(index_readings(suite))


def _statement_changes(readings: list[IndexReading]) -> list[StatementChange]:
    base, others = readings[0], readings[1:]

    def statements(reading: IndexReading) -> dict[str, str]:
        out = {}
        for subset, order in reading.rankings.items():
            out[f'ranking, {subset}'] = ' > '.join(order)
            row = reading.winner[subset]
            out[f'{WINNER} against {BASELINE}, {subset}'] = (
                f'{"above" if row.margin > 0 else "below"}, '
                f'{"significant" if row.p_value < 0.05 else "not significant"} at 0.05'  # noqa: PLR2004
            )
        out['crossing'] = f'mu = {reading.crossing_mu:g}' if reading.crossing_mu is not None else 'none'
        floor = reading.floor
        out['winner and baseline near zero at the highest mu'] = (
            'yes'
            if max(floor[WINNER], floor[BASELINE]) < NEAR_ZERO
            else f'no ({floor[WINNER]:.4f} and {floor[BASELINE]:.4f})'
        )
        return out

    reference = statements(base)
    return [
        StatementChange(
            statement=name,
            index=reading.index,
            selection=reading.selection,
            omega=reference[name],
            other=value,
            protocol=reading.protocol,
        )
        for reading in others
        for name, value in statements(reading).items()
    ]


@dataclass(frozen=True)
class ProtocolScore:
    """A method's mean over a family under every selection protocol, and its gain from the oracle protocol."""

    suite: str
    method: str
    graphs: int
    # the mean Omega under each protocol of :data:`SELECTION_PROTOCOLS`, and under the unmatched protocol
    means: dict[str, float]
    unmatched: float
    # oracle minus held-out, graph by graph, as its mean, its maximum, and the graphs on which it is positive
    oracle_gain: float
    oracle_gain_max: float
    oracle_gain_graphs: int


def protocol_scores(suite: str = 'lfr-om2') -> list[ProtocolScore]:
    """Return the criteria paper's Table 15 under every selection protocol, with each method's oracle gain per graph."""
    scores = method_scores(suite)
    rows = []
    for method in sorted({s.method for s in scores}):
        mine = [s for s in scores if s.method == method]
        gains = [s.gt_omega - s.gt_omega_heldout_graph for s in mine]
        rows.append(
            ProtocolScore(
                suite=suite,
                method=method,
                graphs=len(mine),
                means={p: fmean(s.accuracy(protocol=p) for s in mine) for p in SELECTION_PROTOCOLS},
                unmatched=fmean(s.gt_omega_lottery for s in mine),
                oracle_gain=fmean(gains),
                oracle_gain_max=max(gains),
                oracle_gain_graphs=sum(1 for g in gains if g > 0),
            )
        )
    return rows
