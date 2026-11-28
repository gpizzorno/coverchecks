"""Tests for the method comparison under every selection protocol.

The criteria paper's oracle protocol chooses each graph's setting on the graph it then scores, and the other
protocols never see that graph's result.
"""

from __future__ import annotations

import math

import pytest

from coverchecks.report import sources

# the first realization, from which the published figures were read
R0 = 'lfr-om2-r0'


def test_the_oracle_reading_is_the_selection_tables_matched_column() -> None:
    published = {row.method: row for row in sources.protocol_gap()}
    for row in sources.protocol_scores():
        assert row.means['oracle'] == pytest.approx(published[row.method].matched, abs=1e-12)
        assert row.unmatched == pytest.approx(published[row.method].unmatched, abs=1e-12)


def test_no_protocol_beats_the_oracle_on_any_graph() -> None:
    for suite in sources.COMPARISON_SUITES:
        for score in sources.method_scores(suite):
            for protocol in sources.SELECTION_PROTOCOLS[1:]:
                assert score.accuracy(protocol=protocol) <= score.gt_omega + 1e-12, (suite, score.stem, protocol)


def test_every_protocol_is_recorded_for_every_method() -> None:
    for suite in sources.COMPARISON_SUITES:
        for row in sources.protocol_scores(suite):
            assert not any(math.isnan(value) for value in row.means.values()), (suite, row.method)


def test_the_partitioner_gains_least_from_the_oracle_on_the_lfr_suite() -> None:
    """Leiden has four settings against the others' 12 to 16, and the oracle's gain grows with the grid."""
    gains = {row.method: row.oracle_gain for row in sources.protocol_scores(R0)}
    assert min(gains, key=gains.get) == sources.BASELINE  # ty: ignore[no-matching-overload]
    assert round(gains['OSLOM'], 4) == 0.0055
    assert round(gains[sources.BASELINE], 4) == 0.0026


def test_held_out_selection_moves_the_crossing_to_the_boundary() -> None:
    """The winner's lead at mu = 0.5 is 0.0010 under the oracle and gone under held-out selection."""
    crossings = {r.protocol: r.crossing_mu for r in sources.protocol_readings(R0)}
    assert crossings == {'oracle': 0.6, 'heldout_graph': 0.5, 'heldout_mu': 0.5, 'default': 0.7,
                         'median_setting': 0.6}


def test_the_winners_margin_on_the_overlap_subset_survives_every_protocol() -> None:
    subset = sources.SUBSETS[-1][0]
    for reading in sources.protocol_readings():
        row = reading.winner[subset]
        assert row.margin > 0.07, reading.protocol
        assert row.p_value < 0.001, reading.protocol


def test_under_the_defaults_the_winner_leads_the_whole_suite() -> None:
    [default] = [r for r in sources.protocol_readings() if r.protocol == 'default']
    whole = default.winner[sources.SUBSETS[0][0]]
    assert whole.margin > 0
    assert whole.p_value < 0.05


def test_another_index_has_no_protocol_but_the_oracle() -> None:
    [score] = sources.method_scores()[:1]
    with pytest.raises(ValueError, match='recorded for omega only'):
        score.accuracy('onmi', protocol='default')
    with pytest.raises(ValueError, match='protocol must be one of'):
        score.accuracy(protocol='best')
