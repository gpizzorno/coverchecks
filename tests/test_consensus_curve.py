"""Tests for OSLOM's consensus curve and what its rise in stability costs in overlap (criteria paper, Section 5.5)."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import cast

import pytest
from research_helpers.textmath import to_text

from coverchecks.report import sources
from coverchecks.report.criteria.tables import criteria_tables


def _cell(tau: float, n_runs: int, omega: float, low: float, high: float, overlap: float) -> dict:
    return {'tau': tau, 'n_runs': n_runs, 'omega': omega, 'omega_low': low,
            'omega_high': high, 'k_mean': 250.0, 'overlap_pct': overlap}


def test_the_consensus_curve_is_ordered_and_filterable(tmp_path: Path, monkeypatch) -> None:
    cells = [_cell(0.7, 8, 0.6, 0.5, 0.7, 3.2), _cell(0.5, 16, 0.7, 0.6, 0.8, 5.7),
             _cell(0.5, 8, 0.5, 0.4, 0.6, 6.7)]
    (tmp_path / sources.CONSENSUS_CURVES['Advogato']).write_text(json.dumps({'cells': cells}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert [c.n_runs for c in sources.consensus_curve(0.5)] == [8, 16]
    assert len(sources.consensus_curve()) == 3


def test_overlapping_intervals_are_not_a_resolved_gain(tmp_path: Path, monkeypatch) -> None:
    cells = [_cell(0.5, 512, 0.8645, 0.8441, 0.8850, 4.99),
             _cell(0.5, 1024, 0.8894, 0.8774, 0.9014, 5.35)]
    (tmp_path / sources.CONSENSUS_CURVES['Advogato']).write_text(json.dumps({'cells': cells}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    older, newer = sources.consensus_curve(0.5)
    assert newer.omega > older.omega
    assert not newer.resolved_against(older)


def test_the_whole_range_is_resolved() -> None:
    """The rise across the whole sweep is resolved at both thresholds, though a single doubling need not be."""
    for tau in (0.5, 0.7):
        curve = {cell.n_runs: cell for cell in sources.consensus_curve(tau)}
        counts = sorted(curve)
        assert curve[counts[-1]].resolved_against(curve[counts[0]]), tau


def test_the_overlap_erosion_continues_to_the_end_of_the_range() -> None:
    """At tau = 0.5 the overlap falls at all doublings but one and is lowest at the last, 1,024 runs."""
    curve = sources.consensus_curve(0.5)
    trough = min(curve, key=lambda c: c.overlap_pct)

    assert trough is curve[-1]
    assert sum(b.overlap_pct < a.overlap_pct for a, b in pairwise(curve)) == len(curve) - 2


def test_the_consensus_table_reports_both_thresholds() -> None:
    body = cast('str', criteria_tables['tab:consensus'].emitter())

    assert to_text(r'\tau = 0.5') in body
    assert to_text(r'\tau = 0.7') in body
    # full width, and test_float_classes checks its class and position
    assert body.lstrip().startswith(r'\begin{table}[')
    assert r'\begin{tabular*}{\textwidth}' in body


def test_a_corpus_with_no_consensus_sweep_is_refused() -> None:
    with pytest.raises(ValueError, match='no consensus sweep'):
        sources.consensus_curve(0.7, 'a graph nobody swept')


def _advogato_oslom(arm: str) -> sources.CoverShape:
    """Return the Advogato OSLOM row of `tab:cover-shape` for one weight configuration."""
    return next(s for s in sources.cover_shapes()
                if s.corpus == 'Advogato' and s.method == 'OSLOM' and s.arm == arm)


def test_consensus_costs_overlap_at_every_measured_cell() -> None:
    """At tau = 0.5 consensus has less overlap than a single run at every run count.

    The base runs withhold the graph's own weights, so the single run compared is the unweighted configuration at
    `BASE_RUNS` depth.
    """
    baseline = _advogato_oslom('unweighted').overlap_pct
    cells = sources.consensus_curve(0.5)
    assert cells, 'the tau = 0.5 curve is what the claim is made on'
    assert all(cell.overlap_pct < baseline for cell in cells)


def test_the_regenerated_curve_no_longer_carries_the_defect() -> None:
    """No measurement reads the perfect agreement of covers on disjoint node sets (criteria paper, Section 3.3).

    Covers reloaded with string node ids and scored against a graph with integer ids give that value.
    """
    for tau in (0.5, 0.7):
        for cell in sources.consensus_curve(tau):
            assert cell.omega < 1.0, (tau, cell.n_runs)
