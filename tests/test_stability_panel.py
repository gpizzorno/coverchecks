"""Tests for the stability panel of the criteria paper's Section 5.4.

The panel plots stability under two indices against the share of very small communities.
"""

from __future__ import annotations

import itertools
import statistics as st

from coverchecks.report import sources
from coverchecks.report.criteria.figures import criteria_figures


def test_the_stability_figure_is_a_png() -> None:
    payload = criteria_figures['fig:stability-debris'].emitter()

    assert isinstance(payload, bytes)
    assert payload[:8] == b'\x89PNG\r\n\x1a\n'


def test_the_stability_figure_needs_both_axes_measured() -> None:
    """Every configuration on the panel has a measured share of very small communities and an NMI_max.

    The panel is keyed on NMI_max, not Omega, whose cost is quadratic in community size and highest on the most
    degenerate covers, so `omega` is checked only where present.
    """
    arms = sources.diagnostic_arms()

    assert arms
    assert all(arm.debris_pct == arm.debris_pct for arm in arms)  # not NaN
    assert all(0.0 <= arm.onmi_max <= 1.0 for arm in arms)
    assert all(0.0 <= arm.omega <= 1.0 for arm in arms if arm.omega is not None)


def test_the_panel_keeps_the_arms_omega_cannot_enumerate() -> None:
    """The covers too costly for Omega's enumeration are the most degenerate.

    Their Omega is computed exactly by moments, or estimated by sampling node pairs where the moments are too costly
    as well.
    """
    arms = sources.diagnostic_arms()
    unaffordable = [arm for arm in arms if arm.omega_by_moments or arm.omega_sampled]

    assert unaffordable, 'no arm priced enumeration out. The panel cannot show what it costs'
    enumerated = [arm for arm in arms if not (arm.omega_by_moments or arm.omega_sampled)]
    assert st.median([a.debris_pct for a in unaffordable]) > st.median([a.debris_pct for a in enumerated])
    # the configurations that defeat both exact routes (CD-DAWN on Enron) are amongst the panel's most degenerate
    assert min(a.debris_pct for a in arms if a.omega_sampled) > 95
    assert all(arm.omega is not None for arm in arms), 'every arm should now carry an Omega'


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Return Spearman's rank correlation, with ties averaged."""
    def ranks(values: list[float]) -> list[float]:
        out = [0.0] * len(values)
        for position, index in enumerate(sorted(range(len(values)), key=lambda i: values[i])):
            out[index] = position + 1
        for value in set(values):
            tied = [i for i, v in enumerate(values) if v == value]
            if len(tied) > 1:
                shared = st.fmean(out[i] for i in tied)
                for i in tied:
                    out[i] = shared
        return out
    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.fmean(rx), st.fmean(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    spread = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return numerator / spread


def test_one_weight_pair_among_the_index_flips_is_resolved() -> None:
    """Of the pairs the indices rank oppositely, two are weight pairs, one resolved (criteria paper, Section 5.4)."""
    arms = [a for a in sources.diagnostic_arms() if a.omega is not None]
    pairs = list(itertools.combinations(arms, 2))
    flipped = [(x, y) for x, y in pairs
               if (x.omega > y.omega) != (x.onmi_max > y.onmi_max)]  # ty: ignore[unsupported-operator]
    # a weight pair is the two weight configurations of one method on one graph
    # a bootstrap over the shared seeds resolves both differences in one, OSLOM's on the unrestricted Enron graph
    weight_pairs = [(x, y) for x, y in flipped if (x.corpus, x.method) == (y.corpus, y.method)]
    resolved = []
    for x, _ in weight_pairs:
        versus = sources.weight_view(x.corpus, x.method, 'real').versus_unweighted
        assert versus is not None
        if all(not (versus[index][1] <= 0 <= versus[index][2]) for index in ('omega', 'onmi_max')):
            resolved.append((x.corpus, x.method))
    assert len(weight_pairs) == 2, weight_pairs
    assert resolved == [('Enron (full)', 'oslom')], resolved


def test_the_panel_pattern_survives_the_choice_of_index() -> None:
    """The share of very small communities correlates positively with stability under both indices, most under Omega."""
    arms = [a for a in sources.diagnostic_arms() if a.omega is not None]
    debris = [a.debris_pct for a in arms]
    omega = _spearman(debris, [a.omega for a in arms])  # ty: ignore[invalid-argument-type]
    nmi = _spearman(debris, [a.onmi_max for a in arms])
    # both positive, so the pattern belongs to the covers rather than to the index
    assert omega > 0
    assert nmi > 0
    assert omega > nmi, 'the panel is drawn on Omega, which must not be the weaker association'


def test_the_two_indices_move_in_opposite_directions_on_every_graph() -> None:
    """Omega falls and NMI_max rises on every graph of the shared family, not on a median or a majority."""
    rows = sources.index_debris('shared')
    assert rows, 'the debris family has not been measured'
    for row in rows:
        assert row.omega_last < row.omega_first, row
        assert row.nmi_last > row.nmi_first, row
        assert row.opposite == row.graphs, row


def test_the_mechanism_reverses_when_the_debris_is_not_shared() -> None:
    """Against a reference cover without its very small communities, a shattered cover loses under both indices."""
    (row,) = sources.index_debris('reference')
    assert row.omega_last < row.omega_first
    assert row.nmi_last < row.nmi_first       # falls too, where the shared family's rises
    assert row.opposite == 0
