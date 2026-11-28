"""OSLOM's parameter spread on the real graphs against the gaps between methods there.

The parameters are inert on planted graphs (comparison paper, Section 5.2), but on the two real graphs with a reference
cover, coverage alone moves accuracy by several times the wiki-topcats gap between methods.
"""

from __future__ import annotations

from coverchecks.report import sources


def _spreads() -> dict[tuple[str, str], float]:
    return {(row.suite, row.axis): row.spread for row in sources.real_inertness()}


def test_the_spreads_are_recorded_for_both_corpora_and_axes() -> None:
    assert set(_spreads()) == {(c, a) for c in ('email-Eu-core', 'wiki-topcats') for a in ('threshold', 'coverage')}


def test_on_wiki_topcats_coverage_moves_accuracy_four_times_the_median_gap() -> None:
    median = {row.method: row.median['omega'] for row in sources.transfer('wiki-topcats')}
    gap = median['SLPA'] - median['OSLOM']
    assert round(gap, 4) == 0.0122
    assert _spreads()['wiki-topcats', 'coverage'] > 3.5 * gap


def test_on_email_eu_core_the_margin_exceeds_the_spread() -> None:
    median = {row.method: row.median['omega'] for row in sources.transfer('email-Eu-core')}
    assert median['OSLOM'] - median['SLPA'] > _spreads()['email-Eu-core', 'coverage']


def test_the_planted_record_is_untouched() -> None:
    assert {row.suite for row in sources.inertness()}.isdisjoint({'email-Eu-core', 'wiki-topcats'})
