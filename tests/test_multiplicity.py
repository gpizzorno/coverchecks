"""OSLOM against the partition baseline at four and five memberships per overlapping node."""

from __future__ import annotations

from itertools import pairwise

from coverchecks.report import sources


def _cells() -> dict[tuple[int, float], sources.MultiplicityCell]:
    return {(cell.cap, cell.planted_overlap): cell for cell in sources.multiplicity_margins()}


def test_the_higher_caps_stay_out_of_the_families_every_float_reads() -> None:
    """Four and five memberships are read only by the multiplicity source.

    `tab:methods`, the protocols, and the index readings iterate over `COMPARISON_SUITES`, which holds neither.
    """
    assert not set(sources.CAP_SUITES) & set(sources.COMPARISON_SUITES)
    assert list(sources.MULTIPLICITY_SUITES) == [2, 3, 4, 5]


def test_every_cap_holds_ten_realisations_of_the_whole_grid() -> None:
    for suite in sources.CAP_SUITES:
        scores = sources.method_scores(suite)
        assert len({score.stem for score in scores}) == 360, suite
        assert {sources.realisation_of(score.stem) for score in scores} == set(range(10)), suite
        assert {score.method for score in scores} == {'OSLOM', 'SLPA', 'Leiden', 'ego-splitting', 'CD-DAWN'}


def test_the_first_two_caps_are_the_generalisation_tables_own_figures() -> None:
    cells = _cells()
    for cell in sources.generalisation():
        cap = {'lfr-om2': 2, 'lfr-om3': 3}.get(cell.suite)
        if cap is not None:
            assert abs(cells[(cap, cell.planted_overlap)].margin['omega'] - cell.margin) < 1e-12


def test_the_margin_falls_with_each_added_membership() -> None:
    """The margin falls as memberships are added, one rise below 0.001 excepted (comparison paper, Section 5.4)."""
    cells = _cells()
    for level in (10.0, 30.0):
        margins = [cells[(cap, level)].margin['omega'] for cap in (2, 3, 4, 5)]
        assert all(a > b for a, b in pairwise(margins)), (level, margins)
    margins = [cells[(cap, 50.0)].margin['omega'] for cap in (2, 3, 4, 5)]
    assert all(a > b for a, b in pairwise(margins[:3])), (50.0, margins)
    # the one rise on the extended grid, from four to five memberships at 50 percent, is below 0.001
    assert 0 < margins[3] - margins[2] < 0.001, (50.0, margins)
    assert margins[0] > margins[3], (50.0, margins)


def test_the_fall_is_not_the_drift_in_realised_mixing() -> None:
    """The generator raises realized mixing with the cap, but at mu = 0.1 the margin falls with each membership."""
    realised = sources.multiplicity_realised_mu()
    assert realised[5] > realised[2]
    lowest = sources.multiplicity_margin_at(0.1, 30.0)
    assert all(a > b for a, b in pairwise(lowest[cap] for cap in (2, 3, 4, 5)))


def _decomposition() -> dict[int, sources.MembershipRecovery]:
    return {r.planted: r for r in sources.membership_recovery() if r.suite == f'om{r.planted}' and r.planted > 1}


def test_the_decomposition_reads_every_overlapping_node_at_every_cap() -> None:
    """Each cap pools the 45,000 overlapping nodes of its 150 graphs with planted overlap at mu <= 0.5.

    Over all 270 such graphs (`scope='all'`), the pooled reading holds 81,000.
    """
    rows = _decomposition()
    assert list(rows) == [2, 3, 4, 5]
    assert all(row.nodes == 45_000 for row in rows.values()), {cap: row.nodes for cap, row in rows.items()}
    assert all(row.nodes == 81_000 for row in sources.membership_recovery(scope='all')
               if row.suite == f'om{row.planted}' and row.planted > 1), 'and the pooled reading still has them all'


def test_more_planted_memberships_are_fewer_recovered_in_number() -> None:
    """With each added membership, fewer are recovered in number and in proportion (comparison paper, Section 5.5)."""
    rows = _decomposition()
    assert all(rows[b].held < rows[a].held for a, b in pairwise(rows))
    assert all(rows[b].recovered < rows[a].recovered for a, b in pairwise(rows))  # ty: ignore[unsupported-operator]
    assert rows[5].held < rows[2].held
