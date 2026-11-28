"""Tests for consensus retention, the convergence report, and the fallback rules.

Convergence is exact unanimity of all `n_runs` covers, so an unconverged stream falls back to
`most_representative`, whose score never falls when communities merge.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from coverchecks.consensus import consensus_cover, fallback_cover, most_representative

COVER_A = {0: ['a', 'b'], 1: ['c', 'd']}
COVER_B = {0: ['a', 'c'], 1: ['b', 'd']}


def _graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_edges_from([('a', 'b'), ('b', 'c'), ('c', 'd')])
    return graph


def _constant(graph: nx.Graph, seed: int) -> dict[int, list[str]]:  # noqa: ARG001
    """Converges at once: every run returns the same cover."""
    return {cid: list(members) for cid, members in COVER_A.items()}


def _alternating(graph: nx.Graph, seed: int) -> dict[int, list[str]]:  # noqa: ARG001
    """Never unanimous: the cover depends on the seed's parity."""
    chosen = COVER_A if seed % 2 == 0 else COVER_B
    return {cid: list(members) for cid, members in chosen.items()}


def _retained(path: Path) -> dict[str, Any]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# retention and the report
# ---------------------------------------------------------------------------


def test_converged_stream_retains_its_ensemble_and_a_report(tmp_path: Path) -> None:
    retain = tmp_path / 'stream'
    cover, report = consensus_cover(_graph(), _constant, n_runs=4, max_iterations=3,
                                    seed_base=42, retain_dir=retain)
    assert report['converged'] is True
    assert report['iterations'] == 1
    assert sorted(p.name for p in retain.glob('iter*_run*.json.gz')) == [
        f'iter1_run{run:03d}.json.gz' for run in range(4)
    ]
    written = json.loads((retain / 'report.json').read_text())
    assert written['converged'] is True
    assert written['fallback'] is None
    first = _retained(retain / 'iter1_run000.json.gz')
    assert first['seed'] == 42
    assert first['cover'] == {'0': ['a', 'b'], '1': ['c', 'd']}
    assert sorted(cover) == [0, 1]


def test_unconverged_stream_retains_every_examined_ensemble(tmp_path: Path) -> None:
    """Two loop iterations examine three ensembles, and the fallback picks from the last."""
    retain = tmp_path / 'stream'
    _, report = consensus_cover(_graph(), _alternating, n_runs=4, max_iterations=2,
                                seed_base=42, retain_dir=retain)
    assert report['converged'] is False
    assert report['iterations'] == 2
    assert len(report['distinct_covers_per_iteration']) == 3
    iterations = sorted({_retained(path)['iteration'] for path in retain.glob('iter*_run*.json.gz')})
    assert iterations == [1, 2, 3]
    # the seed that reproduces a run of the ensemble examined at step k is 42 + 100 * (k - 1) + run
    assert _retained(retain / 'iter2_run001.json.gz')['seed'] == 42 + 100 + 1
    assert _retained(retain / 'iter3_run000.json.gz')['seed'] == 42 + 200
    written = json.loads((retain / 'report.json').read_text())
    assert written['fallback'] == 'most_representative'


def test_no_retain_dir_writes_nothing(tmp_path: Path) -> None:
    consensus_cover(_graph(), _constant, n_runs=2, max_iterations=1, seed_base=42)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# the fallback rules
# ---------------------------------------------------------------------------


def test_most_representative_returns_the_majority_cover() -> None:
    covers = [COVER_A, COVER_A, COVER_B]
    assert most_representative(covers) == COVER_A


def test_most_representative_tilts_coarse_as_documented() -> None:
    """Merging never lowers the score, so a minority coarse cover can win.

    With two fine covers and one coarse, the coarse cover keeps the fine covers' two pairs and adds four
    cross pairs at co-association 1/3, so it scores 2 + 4/3 against their 2.
    """
    fine = {0: ['a', 'b'], 1: ['c', 'd']}
    coarse = {0: ['a', 'b', 'c', 'd']}
    assert most_representative([fine, fine, coarse]) == coarse


def test_fallback_rules_cover_the_three_readings() -> None:
    covers = [COVER_A, COVER_A, COVER_B]
    assert fallback_cover(covers, 'representative') == most_representative(covers)
    assert fallback_cover(covers, 'first') == COVER_A
    drawn = fallback_cover(covers, 'random', seed=3)
    assert drawn in (COVER_A, COVER_B)
    assert fallback_cover(covers, 'random', seed=3) == drawn  # reproducible under its seed


def test_unknown_fallback_rule_is_refused() -> None:
    with pytest.raises(ValueError, match='rule'):
        fallback_cover([COVER_A], 'median')
