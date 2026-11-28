"""Tests for EQ beside Q_ov on the validation ladders.

The criteria paper finds that Q_ov prefers covers coarser than the planted one. These tests check whether EQ, the
other widely cited overlapping modularity, shares that preference on the same rungs of the same graphs, and that the
EQ run scored the same ladders as the published validation.
"""

from __future__ import annotations

import math

import pytest

from coverchecks.report import sources

pytestmark = pytest.mark.skipif(not (sources.RUNS / sources.EQ_LADDERS).exists(),
                                reason='runs/eq_ladders.json has not been produced')


def _records(family: str) -> list[dict]:
    return sources._eq_rows(family)  # noqa: SLF001


LADDERS = ('merge', 'split', 'split_structural', 'noise')


def _assert_same_ladders(row: dict, reference: dict) -> None:
    for measure in ('Q_ov', 'Q_dwo'):
        assert math.isclose(row['truth'][measure], reference['truth'][measure], abs_tol=1e-12)
        for ladder in LADDERS:
            assert len(row[ladder]) == len(reference[ladder])
            for rung, ref in zip(row[ladder], reference[ladder], strict=True):
                assert rung.get('k') == ref.get('k')
                assert math.isclose(rung[measure], ref[measure], abs_tol=1e-12)


def test_the_lfr_ladders_are_the_published_ones() -> None:
    """Q_ov and Q_dwo on the EQ run are the `c9/` ladders' scores rung for rung, on the same graphs and covers."""
    published = {row['stem']: row for row in sources.run('c9/qv_lfr_index.json')}
    records = _records('lfr')
    assert sorted(row['stem'] for row in records) == sorted(published)
    for row in records:
        _assert_same_ladders(row, published[row['stem']])


def test_the_published_dblp_subsamples_are_rebuilt_exactly() -> None:
    """The rebuilt draw repeats the criteria paper's five DBLP subsamples, with the same graphs and ladders."""
    records = {row['stem']: row for row in _records('dblp')}
    for reference in sources.run('c9/qv_dblp_k60.json'):
        row = records[reference['stem']]
        assert (row['n_nodes'], row['true_k']) == (reference['n_nodes'], reference['true_k'])
        _assert_same_ladders(row, reference)


def test_the_dblp_ladders_are_the_c9_ones() -> None:
    """The EQ run's DBLP ladders are those of the ten subsamples in `c9/`, rung for rung."""
    records = {row['stem']: row for row in _records('dblp')}
    reference = {row['stem']: row for row in sources.run('c9/qv_dblp_k60x10.json')}
    assert sorted(records) == sorted(reference)
    for stem, row in records.items():
        _assert_same_ladders(row, reference[stem])


def test_dblp_is_ten_distinct_subsamples_including_the_published_five() -> None:
    stems = [row['stem'] for row in _records('dblp')]
    assert len(stems) == len(set(stems)) == 10
    published = {row['stem'] for row in sources.run('c9/qv_dblp_k60.json')}
    assert published <= set(stems)
    sizes = {(row['n_nodes'], row['true_k']) for row in _records('dblp')}
    assert len(sizes) == 10


@pytest.mark.parametrize('family', sources.EQ_FAMILIES)
def test_agreement_partitions_the_graphs(family: str) -> None:
    """The coarser, same, and finer counts take every graph once, and so do each measure's failure entries."""
    agreement = sources.eq_agreement(family)
    assert agreement.eq_coarser_than_q_ov + agreement.same + agreement.eq_finer_than_q_ov == agreement.graphs
    for measure in ('EQ', 'Q_ov'):
        cells = sources.eq_failure(family, measure, 'all')
        assert sum(cell.graphs for cell in cells) == agreement.graphs
        assert sum(cell.peaks for cell in cells) == (agreement.eq_peaks if measure == 'EQ' else agreement.q_ov_peaks)


def test_the_q_ov_cells_match_the_published_failure() -> None:
    """The EQ run's LFR entries for Q_ov are the published realization's entries of `failure_size`."""
    for subset in sources.LADDER_SUBSETS:
        assert sources.eq_failure('lfr', 'Q_ov', subset) == sources.failure_size('lfr', 'Q_ov', subset)


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match='unknown measure'):
        sources.eq_failure('lfr', 'DQ')
    with pytest.raises(ValueError, match='unknown measure'):
        sources.eq_checks('lfr', 'DQ')
    with pytest.raises(ValueError, match='unknown subset'):
        sources.eq_checks('lfr', 'EQ', 'some')
    with pytest.raises(ValueError, match='unknown family'):
        sources.eq_failure('sbm', 'EQ')


# --- the findings --------------------------------------------------------------------


def test_eq_does_not_share_the_coarse_preference_on_lfr() -> None:
    """EQ peaks at the planted cover on 32 of 36 graphs and Q_ov on none, and EQ's maximum is the finer on all 36."""
    agreement = sources.eq_agreement('lfr')
    assert (agreement.graphs, agreement.eq_peaks, agreement.q_ov_peaks) == (36, 32, 0)
    assert agreement.eq_finer_than_q_ov == 36
    assert (agreement.eq_coarser, agreement.q_ov_coarser) == (4, 36)
    # the four misses are the two hardest partition graphs and two overlapping ones, each by a hair
    misses = [cell for subset in ('partition', 'overlapping') for cell in sources.eq_failure('lfr', 'EQ', subset)
              if cell.peaks < cell.graphs]
    assert sorted(cell.requested_mu for cell in misses) == [0.7, 0.75, 0.8, 0.8]  # ty: ignore[invalid-argument-type]
    assert max(cell.score_gap_high for cell in misses) < 0.0005
    assert min(cell.score_gap_low for cell in sources.eq_failure('lfr', 'Q_ov', 'all')) > 0.01


def test_eq_on_the_random_merges_and_the_simple_ladders() -> None:
    """EQ passes the noise, random-split, and degenerate-cover checks on every LFR graph, but not every random merge.

    `eval_eq_ladders.py` walks the random-merge ladder on every graph, and a graph without one would yield no count
    rather than a vacuous pass.
    """
    for subset in ('partition', 'overlapping'):
        checks = sources.eq_checks('lfr', 'EQ', subset)
        assert checks.noise == checks.split == checks.beats_degenerate == checks.graphs
    assert sources.eq_checks('lfr', 'EQ', 'partition').random_merges == 9
    assert sources.eq_checks('lfr', 'EQ', 'overlapping').random_merges == 16
    assert sources.eq_checks('dblp', 'EQ', 'all').random_merges == 1
    for family, subset in (('lfr', 'partition'), ('lfr', 'overlapping'), ('dblp', 'all')):
        assert sources.eq_checks(family, 'Q_ov', subset).random_merges == 0
    assert all(row['merge_random'] for family in ('lfr', 'dblp') for row in sources._eq_rows(family))  # noqa: SLF001


def test_a_graph_without_a_random_merge_ladder_yields_no_count(monkeypatch) -> None:
    """The count is `None`, which the emitter prints as a dash, not a vacuous pass."""
    rows = [dict(row, merge_random=[]) for row in sources._eq_rows('lfr')]  # noqa: SLF001
    # patched where `eq_checks` reads it, in the topic module and not in the package that re-exports it
    monkeypatch.setattr(sources.measure_ladders, '_eq_rows', lambda *_args, **_kwargs: rows)
    assert sources.eq_checks('lfr', 'EQ', 'overlapping').random_merges is None


def test_eq_stays_near_the_venue_cover_on_dblp() -> None:
    """On the ten symmetric DBLP graphs EQ's maximum lies at 53 to 60 venues against 60, and Q_ov's at two on all."""
    [eq] = sources.eq_failure('dblp', 'EQ')
    [q_ov] = sources.eq_failure('dblp', 'Q_ov')
    assert (eq.true_k, eq.preferred_k, eq.preferred_k_low, eq.preferred_k_high, eq.peaks) == (60, 58.5, 53, 60, 3)
    assert (q_ov.preferred_k, q_ov.preferred_k_low, q_ov.preferred_k_high, q_ov.peaks) == (2, 2, 2, 0)
    assert eq.score_gap_high < 0.002
    assert q_ov.score_gap_low > 0.16


def test_eq_prefers_small_structural_splits_where_the_truth_is_coarse() -> None:
    """EQ fails only the other way, where a structurally split cover wins on DBLP and some LFR graphs by < 0.0025."""
    assert sources.eq_checks('lfr', 'EQ', 'partition').structural_split == 9
    assert sources.eq_checks('lfr', 'EQ', 'overlapping').structural_split == 18
    assert sources.eq_checks('dblp', 'EQ').structural_split == 1
    # Q_dwo, one of the criteria paper's measures, also prefers a structural split on eight of the ten subsamples
    assert sources.eq_checks('dblp', 'Q_dwo').structural_split == 2
    for family, subset in (('lfr', 'overlapping'), ('dblp', 'all')):
        assert sources.eq_structural_score_gap(family, 'EQ', subset)[1] < 0.0025
