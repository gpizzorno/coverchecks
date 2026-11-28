"""Tests for the real-weight suite's planted weights, drawn from the weight distributions of real datasets."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks.benchmarks import LFR_DIR, generate_lfr
from coverchecks.benchmarks.weight_samples import digest, load_weight_sample

# three trust levels in unequal proportions, as on Advogato
LEVELS = [0.6] * 30 + [0.8] * 50 + [1.0] * 20


def _graph(weight_mu: float, sample: list[float] = LEVELS):
    return generate_lfr(n_nodes=600, mu=0.4, on=60, om=2, weighted=True, weight_mu=weight_mu,
                        weight_sample=sample, weight_sample_name='levels', seed=11)


def test_every_weight_is_a_value_the_sample_contains() -> None:
    weights = {d['weight'] for *_, d in _graph(0.3).graph.edges(data=True)}
    assert weights <= set(LEVELS)


def test_one_half_gives_no_signal_and_lower_values_favour_internal_edges() -> None:
    with pytest.warns(UserWarning, match='no community signal'):
        flat = _graph(0.5).describe()
    tilted = _graph(0.2).describe()

    assert flat['weight_contrast'] == pytest.approx(1.0, abs=0.03)
    assert tilted['weight_contrast'] > 1.1
    assert tilted['realised_weight_mu'] < flat['realised_weight_mu']


def test_a_heavy_tailed_sample_keeps_its_integers() -> None:
    counts: list[float] = [1] * 70 + [2] * 15 + [5] * 10 + [40, 200, 1000, 3851, 7, 9]
    weights = {d['weight'] for *_, d in _graph(0.3, counts).graph.edges(data=True)}
    assert all(float(w).is_integer() for w in weights)


def test_the_sample_is_named_in_the_params_not_stored() -> None:
    params = _graph(0.3).params
    assert params['weight_distribution'] == 'empirical'
    assert params['weight_sample_name'] == 'levels'
    assert params['weight_sample_size'] == len(LEVELS)
    assert 'weight_sample' not in params


def test_a_sample_for_an_unweighted_graph_is_refused() -> None:
    with pytest.raises(ValueError, match='unweighted'):
        generate_lfr(n_nodes=200, mu=0.3, weighted=False, weight_sample=LEVELS, seed=1)


def _write_sample(data_dir: Path, name: str, values: list[float], *, tamper: bool = False) -> None:
    path = data_dir / 'weight-samples' / f'{name}.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = sorted(values)
    payload = {'name': name, 'sha256': digest(stored),
               'values': [*stored[:-1], 99.0] if tamper else stored}
    with gzip.open(path, 'wt', encoding='utf-8') as handle:
        json.dump(payload, handle)


def test_a_stored_sample_is_checked_against_its_digest(tmp_path: Path) -> None:
    _write_sample(tmp_path, 'good', LEVELS)
    _write_sample(tmp_path, 'bad', LEVELS, tamper=True)

    assert load_weight_sample('good', tmp_path) == sorted(LEVELS)
    with pytest.raises(ValueError, match='digest'):
        load_weight_sample('bad', tmp_path)
    with pytest.raises(FileNotFoundError, match='build_weight_samples'):
        load_weight_sample('absent', tmp_path)


def test_a_graph_drawn_from_a_sample_regenerates_from_its_record(tmp_path: Path) -> None:
    """The replicate builder reloads the sample by name and regenerates the graph exactly."""
    spec = importlib.util.spec_from_file_location(
        'build_replicates', Path(__file__).parent.parent / 'scripts' / 'build_replicates.py')
    assert spec is not None
    assert spec.loader is not None
    replicates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replicates)

    _write_sample(tmp_path, 'levels', LEVELS)
    benchmark = generate_lfr(n_nodes=300, mu=0.3, on=30, om=2, weighted=True,
                             weight_sample=load_weight_sample('levels', tmp_path),
                             weight_sample_name='levels', seed=5)
    path = benchmark.save(tmp_path / LFR_DIR / 'wlev_mu30_on30_om2.json.gz')

    replicates.verify_generator(path, generate_lfr, tmp_path)
