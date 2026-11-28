"""The resolution-limit probe on the ring of cliques (criteria paper, Section 4.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from coverchecks.report import sources
from coverchecks.report.criteria.tables import criteria_tables


def test_the_resolution_sweep_is_ordered_by_ring_size(tmp_path: Path, monkeypatch) -> None:
    rows = [
        {'n_cliques': n, 'n_nodes': n * 4, 'margin': dict.fromkeys(sources.MEASURES, 0.1),
         'holds': dict.fromkeys(sources.MEASURES, False), 'fails': dict.fromkeys(sources.MEASURES, True)}
        for n in (16, 4, 10)
    ]
    (tmp_path / 'resolution_limit.json').write_text(json.dumps(rows))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert [ring.n_cliques for ring in sources.resolution_limits()] == [4, 10, 16]


def test_an_exact_tie_is_neither_a_pass_nor_a_failure(tmp_path: Path, monkeypatch) -> None:
    """`fails` is not `not holds`, since collapsing the two would overstate the result by one ring."""
    rows = [{
        'n_cliques': 14, 'n_nodes': 56,
        'margin': dict.fromkeys(sources.MEASURES, 0.0),
        'holds': dict.fromkeys(sources.MEASURES, False),
        'fails': dict.fromkeys(sources.MEASURES, False),
    }]
    (tmp_path / 'resolution_limit.json').write_text(json.dumps(rows))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    (ring,) = sources.resolution_limits()
    assert not ring.holds['Q_ov']
    assert not ring.fails['Q_ov']
    assert sources.first_failure([ring])['Q_ov'] is None


def test_the_measured_resolution_thresholds_are_what_the_paper_states() -> None:
    """Q_ov fails from six cliques, and the other three measures from 16."""
    first = sources.first_failure(sources.resolution_limits())

    assert first['Q_ov'] == 6
    assert first['Q_dwo'] == first['DQ'] == first['LQ'] == 16


def test_every_measure_fails_the_ring_eventually() -> None:
    """The constraint applies to all four measures, not to one."""
    first = sources.first_failure(sources.resolution_limits())

    assert all(threshold is not None for threshold in first.values())


def test_the_resolution_table_marks_ties_distinctly() -> None:
    body = cast('str', criteria_tables['tab:resolution-limits'].emitter())

    assert '---' in body
    assert r'\label{tab:resolution-limits}' in body


def test_the_ring_crossover_matches_the_closed_form() -> None:
    """Q_d and Q_dwo change sign on the deposited curve where the closed form q(q - 1) + 2 predicts."""
    clique_size = 4
    crossover = clique_size * (clique_size - 1) + 2
    rows = {row['n_cliques']: row for row in sources.run('resolution_limit.json')}
    assert crossover in rows, f'the ring at n={crossover} is not in the deposited curve'
    for measure in ('Q_d', 'Q_dwo'):
        key = {'Q_d': 'DQ', 'Q_dwo': 'Q_dwo'}[measure]
        at = rows[crossover]
        difference = at['merged'][key] - at['truth'][key]
        assert abs(difference) < 1e-9, (measure, difference)
