"""Tests for the reference-free diagnostics' preferences on Enron, counted by index and by instrument.

Omega and NMI_max are two indices of one instrument, stability, and the granularity constraint bars both quality
measures from this comparison, so the count depends on the bookkeeping.
"""

from __future__ import annotations

from coverchecks.report import sources


def _counts() -> dict[tuple[str, str], tuple[int, int, int]]:
    return {(c.corpus, c.bookkeeping): (c.weighted, c.unweighted, c.split) for c in sources.battery_counts()}


def test_the_published_count_is_reproduced() -> None:
    counts = _counts()
    assert counts['Enron (internal)', 'indices, as published'] == (4, 0, 0), '"four of four", internal only'
    assert counts['Enron (full)', 'indices, as published'] == (2, 2, 0), 'the full graph splits 2-2'


def test_counted_by_instrument() -> None:
    counts = _counts()
    assert counts['Enron (internal)', 'instruments, own-weight Q_dwo'] == (3, 0, 0)
    assert counts['Enron (internal)', 'instruments, unit-weight Q_dwo'] == (2, 1, 0)
    assert counts['Enron (full)', 'instruments, own-weight Q_dwo'] == (1, 1, 1)


def test_unit_weight_q_dwo_resolves_a_preference_on_the_unrestricted_graph_only() -> None:
    """Unit-weight Q_dwo prefers the unweighted configuration on unrestricted Enron, and resolves nothing on internal.

    The criteria paper reports this in a footnote to Section 7.2.
    """
    internal = sources.weight_view('Enron (internal)', 'oslom', 'real').versus_unweighted
    full = sources.weight_view('Enron (full)', 'oslom', 'real').versus_unweighted
    assert internal is not None
    assert full is not None
    assert internal['q_dwo_unit'][1] < 0 < internal['q_dwo_unit'][2]
    assert full['q_dwo_unit'][2] < 0


def test_only_seed_agreement_is_admissible_and_it_splits_on_the_full_graph() -> None:
    counts = _counts()
    assert counts['Enron (internal)', 'admissible instruments'] == (1, 0, 0)
    assert counts['Enron (full)', 'admissible instruments'] == (0, 0, 1)


def test_the_published_bookkeeping_is_the_blind_battery_tables() -> None:
    """The published bookkeeping counts exactly the columns of the criteria paper's Table 17."""
    from coverchecks.report.criteria.tables import BLIND_MEASURES  # noqa: PLC0415

    assert sources.BATTERY_BOOKKEEPING['indices, as published'] == tuple(field for field, _ in BLIND_MEASURES)


def test_every_index_belongs_to_exactly_one_instrument() -> None:
    fields = [f for _, group, _ in sources.BATTERY_INSTRUMENTS for f in group]
    assert len(fields) == len(set(fields))
    assert set(sources.BATTERY_BOOKKEEPING['indices, as published']) <= set(fields)
