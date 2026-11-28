"""Tests for the De Meo et al. replication driver (`scripts/eval_werw_replication.py`).

Every configuration sees the same OSLOM seeds, so that a realization yields paired differences, the published walk
starts uniformly with rho = |E| at kappa 20, and De Meo et al.'s significance rule (p < 0.001, df = 9) is applied per
graph.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location(
    'eval_werw_replication', Path(__file__).parent.parent / 'scripts' / 'eval_werw_replication.py')
assert _SPEC is not None
assert _SPEC.loader is not None
driver = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(driver)

CELL = {'gamma': 2, 'beta': 1, 'k': 20, 'sizes': 'B'}


def test_every_arm_gets_the_same_seeds_and_the_published_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str | None, int]] = []
    walks: list[dict[str, Any]] = []

    def fake_oslom(graph: Any, weight: str | None = None, seed: int = 0, **_: Any) -> dict:
        calls.append((weight, seed))
        return {0: sorted(graph.nodes())}

    def fake_werw(graph: Any, **kwargs: Any) -> Any:
        walks.append(kwargs)
        weighted = graph.copy()
        for u, v in weighted.edges():
            weighted[u][v]['weight'] = 1.0
        return weighted

    monkeypatch.setattr(driver, 'oslom', fake_oslom)
    monkeypatch.setattr(driver, 'weighted_by_werw', fake_werw)
    record = driver.run_graph(CELL, 0.3, 0, seeds=(42, 43), timeout=10)

    assert set(record['arms']) == {'none', 'constant', 'werw', 'werw_u'}
    assert calls == [(None, 42), (None, 43), *[('weight', 42), ('weight', 43)] * 3]
    assert [w['reinforce'] for w in walks] == [True, False]
    edges = record['stats']['n_edges'] // 2
    assert all(w['kappa'] == 20 and w['source'] == 'uniform' and w['walks'] == edges for w in walks)


def _record(none: list[float], werw: list[float]) -> dict[str, Any]:
    return {'arms': {'none': [{'nmi_danon': v} for v in none],
                     'werw': [{'nmi_danon': v} for v in werw]}}


def test_the_significance_rule_is_theirs() -> None:
    base = [0.50, 0.52, 0.49, 0.51, 0.50, 0.48, 0.52, 0.50, 0.51, 0.49]
    strong = driver.paired_test(_record(base, [v + 0.1 + 0.001 * i for i, v in enumerate(base)]), 'werw')
    noisy = driver.paired_test(_record(base, [v + (0.02 if i % 2 else -0.015) for i, v in enumerate(base)]),
                               'werw')

    assert strong['significant_gain']
    assert strong['p'] < driver.SIGNIFICANCE
    assert not noisy['significant_gain']
    constant = driver.paired_test(_record(base, [v + 0.05 for v in base]), 'werw')
    assert constant['significant_gain']
    assert constant['p'] == 0.0


def test_unassigned_nodes_are_scored_both_ways() -> None:
    truth = {0: [0, 1, 2], 1: [3, 4, 5]}
    scored = driver.score({0: [0, 1, 2], 1: [3, 4]}, truth, list(range(6)))
    assert scored['unassigned'] == 1
    assert scored['nmi_danon'] == pytest.approx(1.0)
    assert scored['nmi_danon_homeless'] < 1.0


# ---------------------------------------------------------------------------
# the unit-weight control
# ---------------------------------------------------------------------------


def _fake_detection(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, int, set[float]]]:
    """Patch OSLOM and WERW-Kpath, and return a list of each OSLOM call's weight attribute, seed, and edge weights."""
    calls: list[tuple[str | None, int, set[float]]] = []

    def fake_oslom(graph: Any, weight: str | None = None, seed: int = 0, **_: Any) -> dict:
        calls.append((weight, seed, {d.get('weight', 0.0) for *_, d in graph.edges(data=True)}))
        return {0: sorted(graph.nodes())}

    def fake_werw(graph: Any, **_: Any) -> Any:
        weighted = graph.copy()
        for u, v in weighted.edges():
            weighted[u][v]['weight'] = 2.5
        return weighted

    monkeypatch.setattr(driver, 'oslom', fake_oslom)
    monkeypatch.setattr(driver, 'weighted_by_werw', fake_werw)
    return calls


def test_the_constant_arm_runs_weighted_oslom_on_unit_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control runs OSLOM's `-w` on unit weights, which carry none of WERW-Kpath's information."""
    calls = _fake_detection(monkeypatch)
    driver.run_graph(CELL, 0.3, 0, seeds=(42,), timeout=10)

    by_order = dict(zip(driver.ARMS, calls, strict=True))
    assert by_order['none'][0] is None
    assert by_order['constant'][:2] == ('weight', 42)
    assert by_order['constant'][2] == {1.0}
    assert by_order['werw'][2] == {2.5}


def _old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a file of one graph with three configurations and without the unit-weight control."""
    _fake_detection(monkeypatch)
    record = driver.run_graph(CELL, 0.3, 0, seeds=(42, 43), timeout=10)
    del record['arms']['constant'], record['seconds']['constant']
    out = tmp_path / 'cell.json'
    out.write_text(json.dumps({'cell': CELL, 'kappa': driver.KAPPA, 'records': [record]}))
    return out


def _main(monkeypatch: pytest.MonkeyPatch, out: Path, *extra: str) -> None:
    monkeypatch.setattr('sys.argv', ['eval_werw_replication.py', '--gamma', '2', '--beta', '1', '--k', '20',
                                     '--sizes', 'B', '--mu', '0.3', '--realisations', '0',
                                     '--out', str(out), *extra])
    assert driver.main() == 0


def test_a_rerun_adds_the_control_to_a_recorded_graph_at_its_own_seeds(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _old_file(tmp_path, monkeypatch)
    before = json.loads(out.read_text())['records'][0]['arms']
    calls = _fake_detection(monkeypatch)

    _main(monkeypatch, out, '--seeds', '50', '51', '52')

    record = json.loads(out.read_text())['records'][0]
    assert [(w, s) for w, s, _ in calls] == [('weight', 42), ('weight', 43)], 'only the missing arm runs'
    assert [row['seed'] for row in record['arms']['constant']] == [42, 43]
    assert {arm: record['arms'][arm] for arm in before} == before
    assert 'werw_vs_constant' in json.loads(out.read_text())['summary']['0.3']


def test_a_graph_that_no_longer_regenerates_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _old_file(tmp_path, monkeypatch)
    payload = json.loads(out.read_text())
    payload['records'][0]['stats']['n_edges'] += 2
    out.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match='not the one recorded'):
        _main(monkeypatch, out)


def test_the_summary_skips_an_arm_some_graphs_lack() -> None:
    base = [0.5] * 10
    full = {'mu': 0.3, 'stats': {'realised_mu': 0.31},
            'arms': {arm: [{'nmi_danon': v, 'omega': v} for v in base] for arm in driver.ARMS}}
    old = {**full, 'arms': {arm: rows for arm, rows in full['arms'].items() if arm != 'constant'}}

    summary = driver.summarise([full, old])['0.3']

    assert 'constant' not in summary
    assert 'werw_vs_none' in summary
    assert not any(key.endswith('_vs_constant') or key.startswith('constant_') for key in summary)


def test_a_file_from_the_directed_binary_is_not_added_to(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file without `oslom_binary` ran `oslom_dir` on two arcs per edge, and is never paired with a rerun."""
    out = _old_file(tmp_path, monkeypatch)
    payload = json.loads(out.read_text())
    assert payload['records'][0]['oslom_binary'] == 'oslom_undir'
    del payload['records'][0]['oslom_binary']  # as files from the directed binary are written
    out.write_text(json.dumps(payload))

    with pytest.raises(SystemExit):
        _main(monkeypatch, out)
