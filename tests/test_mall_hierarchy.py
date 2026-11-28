"""Tests for OSLOM's hierarchy on Mall et al.'s own Enron graph."""

from __future__ import annotations

from itertools import pairwise

from coverchecks.report import sources

# Mall et al.'s (2014, p. 12, Table 6) counts for OSLOM on SNAP's email-Enron, levels 2-5 (level 1 does not apply)
MALL_COUNTS = (3149, 2177, 2014, 1970)


def test_both_depths_are_complete_and_run_through_the_undirected_binary() -> None:
    for depth in sources.MALL_ENRON_FILES:
        payload = sources.run(sources.MALL_ENRON_FILES[depth])
        assert payload['complete'], depth
        assert payload['oslom_binary'] == 'oslom_undir', depth
        assert payload['n_nodes'] == 36692, depth


def test_the_default_depth_reproduces_mall_et_als_counts_level_by_level() -> None:
    """Every level is within a tenth of Mall et al.'s count, at every seed."""
    levels = sources.mall_levels('10/50')
    assert [level.level for level in levels] == [0, 1, 2, 3]
    for level, theirs in zip(levels, MALL_COUNTS, strict=True):
        assert level.seeds == 10
        assert abs(level.k_min - theirs) / theirs < 0.1
        assert abs(level.k_max - theirs) / theirs < 0.1


def test_the_coarser_levels_are_almost_all_very_small_communities() -> None:
    levels = sources.mall_levels('10/50')
    assert all(a.debris_pct < b.debris_pct for a, b in pairwise(levels))
    assert all(a.k_above_floor > b.k_above_floor for a, b in pairwise(levels))
