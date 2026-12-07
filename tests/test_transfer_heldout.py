"""Tests for held-out selection on the real graphs and `c7_summary` (`scripts/compare_wikitopcats.py`).

The setting is chosen on the other graphs, a single graph yields no held-out figure, and the methods of `C7_SWEEPS` stay
out of the block that `tab:transfer` reads.
"""

from __future__ import annotations

import csv
import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    'compare_wikitopcats', Path(__file__).parent.parent / 'scripts' / 'compare_wikitopcats.py')
assert _SPEC is not None
assert _SPEC.loader is not None
compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare)


def _table(scores: dict[str, dict[str, float]]) -> dict[tuple, dict[str, dict[str, str]]]:
    """Build setting -> graph -> row from setting -> graph -> score."""
    return {(setting,): {graph: {'gt_omega_mean': str(v)} for graph, v in graphs.items()}
            for setting, graphs in scores.items()}


def test_the_setting_is_chosen_on_the_other_graphs() -> None:
    # setting A wins on g1 and g2, and setting B wins on g3 by a lot
    # holding out g3 chooses A, which scores 0.1 there, and holding out g1 or g2 chooses on the remaining pair
    table = _table({'A': {'g1': 0.9, 'g2': 0.8, 'g3': 0.1},
                    'B': {'g1': 0.2, 'g2': 0.3, 'g3': 1.0}})
    # held out g1: train g2,g3 -> A 0.45, B 0.65 -> B, scores 0.2 on g1
    # held out g2: train g1,g3 -> A 0.50, B 0.60 -> B, scores 0.3 on g2
    # held out g3: train g1,g2 -> A 0.85, B 0.25 -> A, scores 0.1 on g3
    assert compare.heldout(table, 'gt_omega_mean', ('g1', 'g2', 'g3')) == pytest.approx(0.2)


def test_one_graph_has_nothing_to_choose_on() -> None:
    table = _table({'A': {'g1': 0.9}})
    assert compare.heldout(table, 'gt_omega_mean', ('g1',)) is None


def test_only_settings_measured_on_every_graph_compete() -> None:
    table = _table({'A': {'g1': 0.5, 'g2': 0.5}, 'B': {'g1': 1.0}})
    assert compare.heldout(table, 'gt_omega_mean', ('g1', 'g2')) == pytest.approx(0.5)


def _write_sweep(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_the_c7_block_waits_for_every_sweep_and_splits_oslom_by_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert compare.c7_summary('email-eu-core') is None

    base = {'gt_f1_mean': 0.5, 'gt_omega_mean': 0.4, 'gt_onmi_mean': 0.3, 'detected_n_communities': 40}
    settings = {
        'OSLOM': [{'threshold': t, 'coverage': 0.5, 'runs': r, 'higher_runs': h}
                  for t in (0.1, 0.2) for r, h in ((3, 3), (10, 50))],
        'SLPA (size shaping off)': [{'threshold': 0.1, 'max_iterations': 50, 'use_dlpa_weights': False}],
        'Leiden': [{'resolution': 1.0}],
        'ego-splitting': [{'local': 'components', 'min_community_size': 3, 'resolution': 1.0}],
        'CD-DAWN': [{'rho0': 0.3, 'theta0': 0.4}],
    }
    for label, (pattern, _) in compare.C7_SWEEPS.items():
        rows = [{**s, **base, 'gt_omega_mean': 0.4 + 0.1 * (s.get('runs', 0) == 10)}
                for s in settings[label]]
        _write_sweep(Path(pattern.format(stem='email_eu_core')), rows)

    summary = compare.c7_summary('email-eu-core')
    assert set(summary) == set(compare.C7_SWEEPS)
    assert summary['OSLOM']['by_depth']['10/50']['omega']['best'] == pytest.approx(0.5)
    assert summary['OSLOM']['by_depth']['3/3']['omega']['best'] == pytest.approx(0.4)
    assert summary['Leiden']['heldout']['omega'] is None, 'one graph: no held-out figure'


def test_the_c33_continuations_are_pooled_only_when_every_one_is_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each real-graph grid is continued to the planted comparison's (`C33_SWEEPS`) for all methods or for none.

    A partial return is refused, since one method's continued grid beside another's original one would tilt the
    comparison, and so is a setting met in two pooled sweeps.
    """
    monkeypatch.chdir(tmp_path)
    stem = 'email_eu_core'
    base = {'gt_f1_mean': 0.5, 'gt_omega_mean': 0.4, 'gt_onmi_mean': 0.3, 'detected_n_communities': 40}
    oslom = {'threshold': 0.1, 'coverage': 0.5, 'runs': 10, 'higher_runs': 50}
    slpa = 'SLPA (size shaping off)'
    published = {
        'OSLOM': oslom, slpa: {'threshold': 0.1, 'max_iterations': 50, 'use_dlpa_weights': False},
        'Leiden': {'resolution': 2.0},
        'ego-splitting': {'local': 'components', 'min_community_size': 3, 'resolution': 1.5},
        'CD-DAWN': {'rho0': 0.3, 'theta0': 0.4},
    }
    for label, (pattern, _) in compare.C7_SWEEPS.items():
        _write_sweep(Path(pattern.format(stem=stem)), [{**published[label], **base}])
    assert compare.c7_summary('email-eu-core')['Leiden']['settings'] == 1, 'no continuation yet: the published grid'

    # the baseline's continuation alone
    leiden = Path(compare.C33_SWEEPS['Leiden'][0].format(stem=stem))
    _write_sweep(leiden, [{'resolution': 4.0, **base, 'gt_omega_mean': 0.6}])
    with pytest.raises(FileNotFoundError, match='continuation sweeps are missing'):
        compare.c7_summary('email-eu-core')

    # every continuation: each method's settings are pooled, and the best is read over both sweeps
    continued = {
        'OSLOM': {**oslom, 'coverage': 1.0}, slpa: {**published[slpa], 'threshold': 0.5},
        'ego-splitting': {**published['ego-splitting'], 'resolution': 4.0}, 'CD-DAWN': {'rho0': 0.1, 'theta0': 0.1},
    }
    for label, patterns in compare.C33_SWEEPS.items():
        for index, pattern in enumerate(patterns):
            path = Path(pattern.format(stem=stem))
            if path != leiden:
                setting = continued[label] if index == 0 else (
                    {**oslom, 'coverage': 0.95} if label == 'OSLOM' else {'rho0': 0.5, 'theta0': 0.4})
                _write_sweep(path, [{**setting, **base}])
    summary = compare.c7_summary('email-eu-core')
    assert {label: row['settings'] for label, row in summary.items()} == {
        'OSLOM': 3, slpa: 2, 'Leiden': 2, 'ego-splitting': 2, 'CD-DAWN': 3}
    assert summary['Leiden']['best']['omega'] == pytest.approx(0.6)
    assert set(summary['OSLOM']['by_depth']) == {'10/50'}

    # a continuation that repeats a published setting
    _write_sweep(leiden, [{'resolution': 2.0, **base}])
    with pytest.raises(ValueError, match='is in both'):
        compare.c7_summary('email-eu-core')


def test_held_out_by_graph_averages_to_the_held_out_score() -> None:
    """The per-graph held-out scores reported for the pooled dataset are those that `heldout` averages."""
    table = _table({'A': {'g1': 0.9, 'g2': 0.8, 'g3': 0.1},
                    'B': {'g1': 0.2, 'g2': 0.3, 'g3': 1.0}})
    by_graph = compare.heldout_by_graph(table, 'gt_omega_mean', ('g1', 'g2', 'g3'))
    assert by_graph == pytest.approx({'g1': 0.2, 'g2': 0.3, 'g3': 0.1})
    assert compare.heldout_by_graph(table, 'gt_omega_mean', ('g1',)) == {}


def test_the_further_subsamples_pool_all_or_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The 20 further subsamples (`C39_SWEEPS`) join the five only when every sweep is back, or are refused."""
    monkeypatch.chdir(tmp_path)
    assert compare.further_sweeps('wikitopcats', compare.C39_SWEEPS) == {}
    assert compare.further_sweeps('email-eu-core', compare.C39_SWEEPS) == {}
    row = {'combination_id': 'c0', 'resolution': '1.0', 'gt_omega_mean': '0.5'}
    _write_sweep(Path(compare.C39_SWEEPS['Leiden'].format(stem=compare.FURTHER_SUBSAMPLES[0])), [row])
    with pytest.raises(FileNotFoundError, match='Collect them all'):
        compare.further_sweeps('wikitopcats', compare.C39_SWEEPS)
    for pattern in compare.C39_SWEEPS.values():
        for stem in compare.FURTHER_SUBSAMPLES:
            _write_sweep(Path(pattern.format(stem=stem)), [row])
    assert compare.further_sweeps('wikitopcats', compare.C39_SWEEPS) == compare.C39_SWEEPS
    assert set(compare.C40_SWEEPS) == set(compare.C28_SWEEPS), 'the rsxu_ sweeps project the methods the rund_ sweeps projected'


def test_a_further_subsample_is_read_from_its_one_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first five read their original sweep and its continuations, and a further subsample its own sweep alone."""
    monkeypatch.chdir(tmp_path)
    five, further = 'wikitopcats_sub00', compare.FURTHER_SUBSAMPLES[0]
    _write_sweep(Path(f'runs/a_{five}/results.csv'), [{'resolution': '1.0', 'gt_omega_mean': '0.4'}])
    _write_sweep(Path(f'runs/b_{five}/results.csv'), [{'resolution': '2.0', 'gt_omega_mean': '0.3'}])
    _write_sweep(Path(f'runs/c_{further}/results.csv'), [{'resolution': '1.0', 'gt_omega_mean': '0.6'},
                                                         {'resolution': '2.0', 'gt_omega_mean': '0.2'}])
    table = compare._setting_table('runs/a_{stem}/results.csv', ('resolution',), (five, further),  # noqa: SLF001
                                   ('runs/b_{stem}/results.csv',), 'runs/c_{stem}/results.csv')
    assert {s: {g: r['gt_omega_mean'] for g, r in rows.items()} for s, rows in table.items()} == {
        ('1.0',): {five: '0.4', further: '0.6'}, ('2.0',): {five: '0.3', further: '0.2'}}
