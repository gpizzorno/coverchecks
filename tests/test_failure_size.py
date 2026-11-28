"""Tests of the size of the quality measures' failure at the planted cover, by mixing parameter.

The medians over the whole mixing range (k = 2, score gap 0.1197) are set by its harder half.
"""

from __future__ import annotations

import json

import pytest

from coverchecks.report import sources


def test_the_per_mu_table_is_reproduced() -> None:
    expected = {  # requested mu: (preferred k, score gap), partition graphs, published realization
        0.1: (5, 0.0105), 0.2: (4, 0.0314), 0.3: (3, 0.0578), 0.4: (3, 0.0882), 0.5: (2, 0.1197),
        0.6: (2, 0.1677), 0.7: (2, 0.2106), 0.75: (2, 0.2379), 0.8: (2, 0.2600),
    }
    cells = sources.failure_size('lfr', 'Q_ov', 'partition')
    assert {c.requested_mu: (c.preferred_k, round(c.score_gap, 4)) for c in cells} == expected
    assert all(c.graphs == 1 for c in cells)
    # one graph per entry, so each `true_k` is that graph's whole count
    assert sources._median([int(c.true_k) for c in cells]) == 21, "the table's 'planted 21'"  # noqa: SLF001


def test_q_ov_never_peaks_at_the_planted_cover_on_any_lfr_graph() -> None:
    cells = sources.failure_size('lfr', 'Q_ov', 'all')
    assert sum(c.graphs for c in cells) == 36
    assert sum(c.peaks for c in cells) == 0
    overlapping = sources.failure_size('lfr', 'Q_ov', 'overlapping')
    assert min(c.preferred_k_low for c in overlapping) == 2
    assert max(c.preferred_k_high for c in overlapping) == 4
    worst = max(overlapping, key=lambda c: c.score_gap_high)
    assert (worst.requested_mu, round(worst.score_gap_high, 4)) == (0.8, 0.2997)


def test_the_ladders_are_the_ones_the_peaks_table_reads() -> None:
    """The ladder run of the published realization reproduces `quality_validation.json`, to summation order."""
    published = {row['stem']: row for row in sources.run('quality_validation.json')}
    rerun = {row['stem']: row for row in sources.run(sources.LADDER_FAMILIES['lfr'][0])}
    assert published.keys() == rerun.keys()
    for stem, row in published.items():
        for measure in sources.MEASURES:
            assert rerun[stem]['truth'][measure] == pytest.approx(row['truth'][measure], abs=1e-12)
            assert [r[measure] for r in rerun[stem]['merge']] == pytest.approx(
                [r[measure] for r in row['merge']], abs=1e-12)


def test_the_failure_holds_on_every_realisation_of_both_generators() -> None:
    for family in ('lfr', 'sbm'):
        cells = sources.failure_size(family, 'Q_ov', 'all', published_only=False)
        assert sum(c.graphs for c in cells) == 360, family
        assert sum(c.peaks for c in cells) == 0, family


def test_q_dwo_peaks_at_the_truth_only_where_mixing_is_weak() -> None:
    cells = {c.requested_mu: c for c in sources.failure_size('lfr', 'Q_dwo', 'partition', published_only=False)}
    assert cells[0.1].peaks == cells[0.2].peaks == 10
    assert all(cells[mu].peaks == 0 for mu in (0.6, 0.7, 0.75, 0.8))


def test_nothing_peaks_on_the_dblp_partition_reference() -> None:
    for measure in ('Q_ov', 'Q_dwo', 'DQ', 'LQ'):
        [cell] = sources.failure_size('dblp-partition', measure, 'all', published_only=False)
        assert (cell.graphs, cell.peaks) == (10, 0), measure  # ten distinct graphs, the published five and five more


def test_an_unknown_subset_is_refused() -> None:
    with pytest.raises(ValueError, match='choose from'):
        sources.failure_size('lfr', 'Q_ov', 'some')


def test_the_excess_is_negative_where_the_truth_wins(tmp_path, monkeypatch) -> None:
    row = {'stem': 'g', 'true_k': 3, 'requested_mu': 0.1, 'overlap_pct': 0.0,
           'truth': {'Q_ov': 0.9}, 'merge': [{'k': 2, 'Q_ov': 0.8}, {'k': 1, 'Q_ov': 0.0}],
           'split': [{'k': 4, 'Q_ov': 0.85}]}
    (tmp_path / 'c9').mkdir()
    (tmp_path / 'c9' / 'qv_lfr_index.json').write_text(json.dumps([row]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)
    [cell] = sources.failure_size('lfr', 'Q_ov')
    assert cell.score_gap == pytest.approx(-0.05)
    assert (cell.peaks, cell.preferred_k) == (1, 3)
