"""Tests for the replicate-suite builder (`scripts/build_replicates.py`).

A replicate differs from realization 0 only in its seed, so the builder checks that the generator still
reproduces the stored graph, and each replicate records its provenance.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks.benchmarks import LFR_DIR, generate_lfr

_SPEC = importlib.util.spec_from_file_location(
    'build_replicates', Path(__file__).parent.parent / 'scripts' / 'build_replicates.py')
assert _SPEC is not None
assert _SPEC.loader is not None
replicates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replicates)


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    """Write a two-graph weighted LFR suite as `build_lfr.py --weighted --prefix w` would."""
    root = tmp_path / LFR_DIR
    rows = []
    for mu in (0.2, 0.4):
        benchmark = generate_lfr(n_nodes=200, mu=mu, on=20, om=2, weighted=True,
                                 min_community=20, max_community=50, seed=42)
        stem = f'wlfr_mu{round(mu * 100)}_on20_om2'
        benchmark.save(root / f'{stem}.json.gz')
        rows.append({'stem': stem, 'dataset': f'lfr:{stem}', **benchmark.describe()})
    (root / 'windex.json').write_text(json.dumps(rows))
    return tmp_path


def test_an_unchanged_generator_reproduces_the_stored_graph(suite: Path) -> None:
    replicates.verify_generator(suite / LFR_DIR / 'wlfr_mu20_on20_om2.json.gz', generate_lfr)


def test_a_graph_the_generator_cannot_reproduce_is_refused(suite: Path) -> None:
    path = suite / LFR_DIR / 'wlfr_mu20_on20_om2.json.gz'
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    payload['edges'] = payload['edges'][1:]
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        json.dump(payload, handle)

    with pytest.raises(RuntimeError, match='does not regenerate'):
        replicates.verify_generator(path, generate_lfr)


def test_a_replicate_changes_only_the_seed_and_records_its_provenance(suite: Path) -> None:
    index = replicates.build('wlfr', 3, suite)
    rows = json.loads(index.read_text())

    assert index.name == 'r03_windex.json'
    assert [r['stem'] for r in rows] == ['r03_wlfr_mu20_on20_om2', 'r03_wlfr_mu40_on20_om2']
    assert all(r['realisation'] == 3 and r['generator_seed'] == 1003 for r in rows)
    assert rows[0]['source_stem'] == 'wlfr_mu20_on20_om2'
    with gzip.open(suite / LFR_DIR / 'r03_wlfr_mu20_on20_om2.json.gz', 'rt') as handle:
        params = json.load(handle)['params']
    with gzip.open(suite / LFR_DIR / 'wlfr_mu20_on20_om2.json.gz', 'rt') as handle:
        original = json.load(handle)['params']
    assert params == {**original, 'seed': 1003}
    assert rows[0]['weight_mu'] == pytest.approx(0.3)


def test_a_replicate_is_not_overwritten_by_accident(suite: Path) -> None:
    replicates.build('wlfr', 1, suite)
    with pytest.raises(FileExistsError):
        replicates.build('wlfr', 1, suite)
    replicates.build('wlfr', 1, suite, force=True)


def test_any_suite_can_be_named_by_its_index(suite: Path) -> None:
    """A suite outside `SUITES` replicates by the same rule."""
    root = suite / LFR_DIR
    (root / 'wenr20_index.json').write_text((root / 'windex.json').read_text())

    index = replicates.build('wenr20_index.json', 2, suite)

    assert index.name == 'r02_wenr20_index.json'
    rows = json.loads(index.read_text())
    assert rows[0]['stem'] == 'r02_wlfr_mu20_on20_om2'
    assert rows[0]['dataset'] == 'lfr:r02_wlfr_mu20_on20_om2'
    assert rows[0]['generator_seed'] == 1002


def test_a_replicate_index_is_not_a_suite(suite: Path) -> None:
    replicates.build('wlfr', 1, suite)
    with pytest.raises(ValueError, match='replicate index'):
        replicates.suite_spec('r01_windex.json', suite)
    with pytest.raises(FileNotFoundError, match='in 0 suite directories'):
        replicates.suite_spec('absent_index.json', suite)
