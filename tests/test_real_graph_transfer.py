"""Tests for the transfer to the real graphs with a reference cover (comparison paper, Section 6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverchecks.report import sources


def _wikitopcats(**overrides) -> dict:
    payload = {
        'planted_k': {'sub00': 60, 'sub01': 52},
        'methods': {
            'SLPA': {
                'settings': 240, 'graphs': 5, 'k_median': 76.0,
                'best': {'f1': 0.30, 'omega': 0.17, 'onmi': 0.06},
                'median': {'f1': 0.24, 'omega': 0.14, 'onmi': 0.04},
            },
            'OSLOM': {
                'settings': 15, 'graphs': 5, 'k_median': 366.0,
                'best': {'f1': 0.18, 'omega': 0.15, 'onmi': 0.05},
                'median': {'f1': 0.17, 'omega': 0.13, 'onmi': 0.04},
            },
        },
        'floors': [
            {'floor': 1, 'k': 297.0, 'avg_size': 21.0, 'f1': 0.17, 'omega': 0.155, 'onmi': 0.04},
            {'floor': 20, 'k': 65.0, 'avg_size': 85.0, 'f1': 0.25, 'omega': 0.154, 'onmi': 0.04},
        ],
    }
    payload.update(overrides)
    return payload


def test_the_transfer_table_is_ordered_by_the_metric_it_is_read_on(
    tmp_path: Path, monkeypatch,
) -> None:
    (tmp_path / 'wikitopcats_comparison.json').write_text(json.dumps(_wikitopcats()))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert [row.method for row in sources.transfer()] == ['SLPA', 'OSLOM']
    assert sources.planted_communities() == (52, 60)


def test_the_size_floor_rows_are_the_same_cover_seen_four_ways(
    tmp_path: Path, monkeypatch,
) -> None:
    """The rows are one cover at two size floors, so a metric that moves across them responds to the dropped ones."""
    (tmp_path / 'wikitopcats_comparison.json').write_text(json.dumps(_wikitopcats()))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    floors = sources.size_floor()
    assert [f.floor for f in floors] == [1, 20]
    assert floors[1].k < floors[0].k
    assert floors[1].omega == pytest.approx(floors[0].omega, abs=0.01)


def test_the_two_real_graphs_have_different_leaders() -> None:
    """OSLOM leads on email-Eu-core and SLPA on wiki-topcats, under every metric and both readings.

    On email-Eu-core OSLOM and SLPA keep their grids of 15 and 240 settings, and OSLOM's median cover has fewer
    communities than the reference cover has departments.
    """
    def leader(corpus: str) -> str:
        rows = sources.transfer(corpus)
        leaders = {max(rows, key=lambda r, c=c, m=m: getattr(r, c)[m]).method
                   for c in ('best', 'median') for m in sources.TRANSFER_METRICS}
        assert len(leaders) == 1, (corpus, leaders)
        return leaders.pop()

    assert leader('email-Eu-core') == 'OSLOM'
    assert leader('wiki-topcats') == 'SLPA'

    eu = {row.method: row for row in sources.transfer('email-Eu-core')}
    # the grids' asymmetry, which favours SLPA, holds on email-Eu-core too
    assert (eu['OSLOM'].settings, eu['SLPA'].settings) == (15, 240)

    departments, _ = sources.planted_communities('email-Eu-core')
    assert eu['OSLOM'].k_median < departments, 'the sentence says fewer communities than the reference holds'
