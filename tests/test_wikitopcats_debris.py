"""OSLOM's share of very small communities on the wiki-topcats subsamples (comparison paper, Section 6.4)."""

from __future__ import annotations

from coverchecks.report import sources


def test_the_size_floor_table_reads_each_subsample_at_its_own_best_setting() -> None:
    debris = sources.wikitopcats_debris()
    assert set(debris.selected) == {'sub00', 'sub01', 'sub02', 'sub03', 'sub04'}
    assert {coverage for _, coverage in debris.selected.values()} == {0.9}, 'not the default coverage 0.5'
    assert sources.OSLOM_DEFAULT not in set(debris.selected.values())


def test_tables_12_and_13_count_different_things() -> None:
    debris = sources.wikitopcats_debris()
    assert debris.table13_k == 297.0, 'mean k of the per-graph selected covers'
    assert round(debris.table12_k_median) == 366, 'median over settings of the grid-averaged k'


def test_no_reading_of_the_covers_gives_seventy_four_per_cent() -> None:
    debris = sources.wikitopcats_debris()
    assert round(debris.table13, 1) == 65.8
    assert round(debris.default, 1) == 61.2
    assert (round(debris.low, 1), round(debris.high, 1)) == (51.6, 67.5)
    assert debris.high < 73.5
