"""Tests for the like-for-like Mall et al. comparison (`scripts/eval_mall_enron.py`).

The quantity compared is OSLOM's community count at every hierarchical level of one run, over seeds.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.methods.oslom import DEFAULT_BINARY

_SPEC = importlib.util.spec_from_file_location(
    'eval_mall_enron', Path(__file__).parent.parent / 'scripts' / 'eval_mall_enron.py')
assert _SPEC is not None
assert _SPEC.loader is not None
mall = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mall)


def test_the_summary_is_the_range_of_counts_per_level() -> None:
    records = [{'levels': [{'level': 0, 'k': 30}, {'level': 1, 'k': 6}]},
               {'levels': [{'level': 0, 'k': 34}]}]
    assert mall.summarise(records) == [
        {'level': 0, 'seeds': 2, 'k_min': 30, 'k_max': 34, 'k_mean': 32.0},
        {'level': 1, 'seeds': 1, 'k_min': 6, 'k_max': 6, 'k_mean': 6.0},
    ]


@pytest.mark.oslom
@pytest.mark.skipif(not DEFAULT_BINARY.exists(), reason='OSLOM binary not built')
def test_a_run_records_every_level_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    graph = nx.planted_partition_graph(8, 30, 0.5, 0.02, seed=3, directed=True)
    edges = tmp_path / 'toy.csv'
    edges.write_text('source,target\n' + ''.join(f'{u},{v}\n' for u, v in graph.edges()))
    out = tmp_path / 'mall.json'
    argv = ['eval_mall_enron.py', '--dataset', f'edgelist:{edges}', '--seeds', '42', '43',
            '--oslom-runs', '3', '--keep-covers', '--out', str(out)]
    monkeypatch.setattr(sys, 'argv', argv)
    assert mall.main() == 0

    payload = json.loads(out.read_text())
    assert [r['seed'] for r in payload['records']] == [42, 43]
    assert payload['complete'] is True
    assert all(r['levels'] and r['levels'][0]['level'] == 0 for r in payload['records'])
    assert payload['summary'][0]['seeds'] == 2
    assert any((tmp_path / 'mall_covers').iterdir())

    capsys.readouterr()
    assert mall.main() == 0
    assert capsys.readouterr().out.count('already recorded') == 2


def test_a_file_from_the_directed_binary_is_not_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file written through `oslom_dir` does not count its seeds towards a rerun."""
    graph = nx.planted_partition_graph(4, 20, 0.5, 0.02, seed=3, directed=False)
    edges = tmp_path / 'toy.csv'
    edges.write_text('source,target\n' + ''.join(f'{u},{v}\n{v},{u}\n' for u, v in graph.edges()))
    out = tmp_path / 'mall.json'
    out.write_text(json.dumps({'records': [{'seed': 42, 'levels': []}]}))  # no oslom_binary, as in the first run
    monkeypatch.setattr(sys, 'argv', ['eval_mall_enron.py', '--dataset', f'edgelist:{edges}', '--seeds', '42',
                                      '--out', str(out)])
    with pytest.raises(SystemExit):
        mall.main()
