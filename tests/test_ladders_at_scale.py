"""The quality-measure ladders on the LFR family at 10,000 and 50,000 nodes (criteria paper, Section 4)."""

from __future__ import annotations

from coverchecks.report import sources
from coverchecks.report.common import CORPUS_ROLES


def _rows() -> dict[str, sources.LadderScale]:
    return {row.family: row for row in sources.ladder_scale()}


def test_every_realisation_of_both_sizes_was_put_through_the_ladders() -> None:
    rows = _rows()
    assert (rows['lfr10k'].nodes, rows['lfr10k'].graphs) == (10_000, 36 * 5)
    assert (rows['lfr50k'].nodes, rows['lfr50k'].graphs) == (50_000, 24 * 3)
    assert max(rows['lfr50k'].score_gap) == 0.6, 'the larger size stops at mu = 0.6, as §3.4 says'


def test_the_ladders_at_scale_follow_the_protocol() -> None:
    """The merge ladder runs to one community, and the split and noise ladders have the protocol's rungs.

    The protocol is that of the criteria paper's Section 4.1.
    """
    for family in ('lfr10k', 'lfr50k'):
        for row in sources._ladder_rows(family, published_only=False):  # noqa: SLF001
            assert [rung['k'] for rung in row['merge']] == list(range(row['true_k'] - 1, 0, -1)), row['stem']
            assert len(row['split']) == len(row['split_structural']) == 8, row['stem']
            assert len(row['noise']) == 7, row['stem']


def test_q_ov_never_peaks_at_the_planted_cover_at_any_size() -> None:
    """The failure is not a property of one graph size (criteria paper, Sections 4.2 and 9.1)."""
    assert all(row.peaks == 0 for row in sources.ladder_scale())


def test_the_damping_strengthens_with_size_and_the_failure_stops_growing() -> None:
    """Damping grows tens of times at each step in size, and the median margin moves by hundredths at most.

    The damping is the mechanism of the criteria paper's Section 4.3.
    """
    one, ten, fifty = (_rows()[f] for f in sources.LADDER_SCALE_FAMILIES)
    assert one.damping[0] / ten.damping[1] > 50
    assert ten.damping[1] / fifty.damping[1] > 20
    assert all(0 < ten.score_gap[mu] - one.score_gap[mu] < 0.02 for mu in ten.score_gap)
    assert all(abs(fifty.score_gap[mu] - ten.score_gap[mu]) < 0.005 for mu in fifty.score_gap)


def test_both_large_sizes_are_corpora_of_the_ladders() -> None:
    """Both sizes serve the ladders, and the larger the matched comparison (criteria paper, Sections 4 and 6.1)."""
    roles = CORPUS_ROLES['criteria']
    assert roles['LFR planted-overlap, 10,000 nodes'] == ('sec:peak',)
    assert roles['LFR planted-overlap, 50,000 nodes'] == ('sec:peak', 'sec:matched')
    names = {corpus.name for corpus in sources.corpora()}
    assert set(roles) <= names
