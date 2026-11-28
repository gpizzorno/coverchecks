"""Tests for consensus intervals that resample streams rather than pairs of streams."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'analyse_consensus', Path(__file__).parent.parent / 'scripts' / 'analyse_consensus.py')
assert _SPEC is not None
assert _SPEC.loader is not None
consensus = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(consensus)


def test_identical_streams_collapse_the_interval() -> None:
    intervals = consensus.stream_intervals([[1.0] * 4 for _ in range(4)])
    assert intervals['stream_low'] == intervals['stream_high'] == 1.0
    assert intervals['jackknife_se'] == 0.0


def test_a_stream_is_never_compared_with_itself() -> None:
    """With every off-diagonal equal, resampling can only return that value."""
    matrix = [[1.0 if i == j else 0.5 for j in range(4)] for i in range(4)]
    intervals = consensus.stream_intervals(matrix, draws=500)
    assert intervals['stream_low'] == intervals['stream_high'] == pytest.approx(0.5)


def test_the_advogato_doubling_claims_hold_under_the_stream_interval() -> None:
    """Under the stream interval, every doubling on Advogato but the last separates at tau = 0.7.

    At tau = 0.5 three of seven do not, and the t interval over the 28 pairs resolves all of them. The sweep is the
    `oslom_undir` one (criteria paper, Section 5.5).
    """
    verdicts = {(v.tau, v.interval): v for v in sources.consensus_doublings('Advogato')}
    assert verdicts[0.7, 'stream'].resolved == (16, 32, 64, 128, 256, 512)
    assert len(verdicts[0.5, 'stream'].resolved) == 4
    assert all(len(verdicts[tau, 't'].resolved) == 7 for tau in (0.5, 0.7)), 't is too narrow to refuse any'
    assert len(verdicts[0.7, 'jackknife'].resolved) == 4
    assert len(verdicts[0.5, 'jackknife'].resolved) == 3
    assert all(verdicts[tau, kind].span_resolved for tau in (0.5, 0.7) for kind in sources.CONSENSUS_INTERVALS)


def test_the_advogato_doublings_on_their_paired_differences() -> None:
    """On paired differences, every resolved doubling on Advogato is a rise (criteria paper, Section 5.5).

    Only the doubling to 1,024 runs at tau = 0.5 is not resolved.
    """
    doublings = sources.consensus_paired_doublings('Advogato')
    assert len(doublings) == 14
    unresolved = [(d.tau, d.n_runs) for d in doublings if not d.resolved]
    assert unresolved == [(0.5, 1024)]
    assert all(d.difference > 0 for d in doublings if d.resolved)


def test_the_stream_interval_is_never_narrower_with_eight_streams() -> None:
    """Every setting has eight streams, and its stream interval is never narrower than its pair interval."""
    cells = [(corpus, c) for corpus in sources.CONSENSUS_CURVES for c in sources.consensus_curve(corpus=corpus)]
    assert {c.streams for _, c in cells} == {8}
    narrower = [(corpus, c.tau, c.n_runs) for corpus, c in cells
                if (c.stream_high - c.stream_low) < (c.omega_high - c.omega_low)]
    assert narrower == []
