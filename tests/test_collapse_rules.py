"""The gap between Omega and the Adjusted Rand index under several collapse rules (the criteria paper's Table 11)."""

from __future__ import annotations

import contextlib

import pytest

from coverchecks.report import sources


def test_the_first_rule_reproduces_the_harness_ari_exactly() -> None:
    """The first rule matches the sweep's own ARI wherever it was recorded, which is on the first realization only."""
    checked = 0
    for name in ('collapse_rules.json',):
        for first in (True, False):
            with sources.first_realisation() if first else contextlib.nullcontext():
                for cell in sources.run(name)['cells']:
                    if cell['harness_ari'] is not None:
                        assert cell['ari']['first'] == pytest.approx(cell['harness_ari'], abs=1e-12)
                        checked += 1
    assert checked


def test_the_replaced_tables_input_predates_the_current_covers() -> None:
    """`accuracy_measures.json` comes from SLPA sweeps older than the current covers, whose band counts differ."""
    published = {row.band: row for row in sources.measure_gap()[0]}
    with sources.first_realisation():
        current = {row.band: row for row in sources.collapse_gaps('SLPA')}
    assert [published[band].cells for band in published] == [13, 134, 429]
    assert [current[band].cells for band in current] == [13, 132, 431]
    assert round(current['more than 10'].gaps['first'], 4) == 0.0722


def test_the_rule_decides_the_sign_of_the_gap() -> None:
    """Keeping each node where most of its arcs go, SLPA's ARI exceeds its Omega in the high band."""
    high = {row.band: row for row in sources.collapse_gaps('SLPA')}['more than 10']
    assert high.gaps['first'] > 0
    assert high.gaps['random'] > 0
    assert high.gaps['arc_majority'] < 0


def test_within_strata_the_gap_tracks_overlap_for_oslom_and_reverses_for_slpa() -> None:
    oslom = [s for s in sources.collapse_strata('OSLOM', 'arc_majority')
             if s.stratum == 'detectable' and s.planted_overlap > 0]
    slpa = [s for s in sources.collapse_strata('SLPA', 'arc_majority') if s.stratum == 'detectable']
    assert all(s.rho > 0.5 for s in oslom)
    # negative at every overlap level, but weaker with overlap on SLPA's grid extended to thresholds 0.25 to 0.5
    # (`pext_`), at -0.94, -0.90, -0.73, and -0.54 for 0, 10, 30, and 50 percent
    assert all(s.rho < -0.5 for s in slpa)
    with sources.first_realisation():
        first = [s for s in sources.collapse_strata('SLPA', 'arc_majority') if s.stratum == 'detectable']
    assert all(s.rho < -0.9 for s in first)
