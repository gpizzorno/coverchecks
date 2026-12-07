"""Module for reading the partition ceiling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import fmean

from coverchecks.report.sources.core import (
    ACCURACY_INDICES,
    PRODUCERS,
    STABILITY_STRATA,
    _realised_mu,
    mixing_parameter,
    run,
)

# one file per planted family, written by `scripts/eval_partition_ceiling.py`
CEILING_SUITES: dict[str, str] = {
    'lfr-om2': 'partition_ceiling.json',
    'lfr-om3': 'partition_ceiling_om3.json',
    'sbm': 'partition_ceiling_sbm.json',
}
# collapse rules of the planted cover
CEILING_RULES = ('arc_majority', 'largest', 'smallest', 'random_mean', 'random_best')
# LFR suites at four and five memberships
CAP_CEILING_SUITES: dict[str, str] = {
    'lfr-om4': 'partition_ceiling_om4_replicated.json',
    'lfr-om5': 'partition_ceiling_om5_replicated.json',
}

for _suite, _name in CEILING_SUITES.items():
    PRODUCERS[_name] = f'python scripts/eval_partition_ceiling.py --suite {_suite} --workers 8'

for _suite, _name in CAP_CEILING_SUITES.items():
    PRODUCERS[_name] = f'python scripts/eval_partition_ceiling.py --suite {_suite}-replicated --workers 9'


@dataclass(frozen=True)
class CeilingGraph:
    """The scores on a planted graph of the best collapse of its planted cover, and of each method."""

    suite: str
    stem: str
    mu: float
    planted_overlap: float
    # by index, the best score over the collapse rules, a lower bound on the best score of any partition
    ceiling: dict[str, float]
    rules: dict[str, dict[str, float]]
    # the mean over seeds at the setting selected by the matched protocol on the uncollapsed covers
    oslom: dict[str, float]
    # the same covers collapsed by arc majority
    collapsed: dict[str, float]
    # the collapsed covers, with the setting selected again on them
    collapsed_reselected: dict[str, float]
    leiden: dict[str, float]
    realised_mu: float = math.nan

    @property
    def mixing(self) -> float:
        """Return the mixing parameter declared by :data:`MIXING`."""
        return mixing_parameter(self.mu, self.realised_mu)


def ceiling_graphs(suite: str = 'lfr-om2') -> list[CeilingGraph]:
    """Read one family's partition ceiling and collapse ablation, one row per graph."""
    realised = _realised_mu()
    rows = []
    for graph in run({**CEILING_SUITES, **CAP_CEILING_SUITES}[suite])['graphs']:
        pick = lambda scores: {m: float(scores[m]) for m in ACCURACY_INDICES}  # noqa: E731
        rows.append(
            CeilingGraph(
                suite=suite,
                stem=graph['stem'],
                mu=float(graph['mu']),
                planted_overlap=float(graph['planted_overlap']),
                ceiling=pick(graph['ceiling']['best']),
                rules={rule: pick(graph['ceiling']['rules'][rule]) for rule in CEILING_RULES},
                oslom=pick(graph['oslom']['selected']['detected']),
                collapsed=pick(graph['oslom']['selected']['collapsed']),
                collapsed_reselected=pick(graph['oslom']['reselected']['collapsed']),
                leiden=pick(graph['leiden']),
                realised_mu=realised.get(graph['stem'], math.nan),
            )
        )
    return rows


@dataclass(frozen=True)
class CeilingCell:
    """The ceiling and every score, as means over graphs, for a family, mixing range, and overlap level."""

    suite: str
    stratum: str
    planted_overlap: float
    graphs: int
    ceiling: float
    leiden: float
    oslom: float
    collapsed: float
    above_ceiling: int
    collapsed_wins: int

    @property
    def margin(self) -> float:
        """Return OSLOM's margin over Leiden."""
        return self.oslom - self.leiden

    @property
    def collapsed_margin(self) -> float:
        """Return the margin over Leiden of OSLOM collapsed to one membership per node."""
        return self.collapsed - self.leiden


def ceiling_cells(suite: str = 'lfr-om2', index: str = 'omega') -> list[CeilingCell]:
    """Aggregate :func:`ceiling_graphs` by mixing range and planted overlap."""
    graphs = ceiling_graphs(suite)
    cells = []
    for stratum, keep in STABILITY_STRATA[1:]:
        for overlap in sorted({g.planted_overlap for g in graphs}):
            group = [g for g in graphs if keep(g.mixing) and g.planted_overlap == overlap]
            if not group:
                continue
            cells.append(
                CeilingCell(
                    suite=suite,
                    stratum=stratum,
                    planted_overlap=overlap,
                    graphs=len(group),
                    ceiling=fmean(g.ceiling[index] for g in group),
                    leiden=fmean(g.leiden[index] for g in group),
                    oslom=fmean(g.oslom[index] for g in group),
                    collapsed=fmean(g.collapsed_reselected[index] for g in group),
                    above_ceiling=sum(1 for g in group if g.oslom[index] > g.ceiling[index]),
                    collapsed_wins=sum(1 for g in group if g.collapsed_reselected[index] > g.leiden[index]),
                )
            )
    return cells
