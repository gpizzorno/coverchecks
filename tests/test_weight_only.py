"""Tests for the weights-only suite, whose planted communities live only in the weights.

The rewiring keeps every node's degrees and memberships and removes the block structure, a no-spread channel has
exactly two weights, stored suites are untouched by the topology and weight-exponent options, and such a graph
regenerates exactly from its record.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from coverchecks.benchmarks import LFR_DIR, generate_lfr
from coverchecks.methods.oslom import DEFAULT_BINARY, oslom
from coverchecks.scoring import _score_against_reference

_SPEC = importlib.util.spec_from_file_location(
    'build_replicates', Path(__file__).parent.parent / 'scripts' / 'build_replicates.py')
assert _SPEC is not None
assert _SPEC.loader is not None
replicates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replicates)


def _pair(**kwargs: object) -> tuple:
    common: dict[str, Any] = {'n_nodes': 400, 'mu': 0.3, 'on': 40, 'om': 2, 'weighted': True, 'weight_mu': 0.05,
              'seed': 7, **kwargs}
    return generate_lfr(**common), generate_lfr(topology='random', **common)


def test_rewiring_keeps_degrees_and_memberships_and_removes_the_blocks() -> None:
    planted, rewired = _pair()

    assert dict(planted.graph.out_degree()) == dict(rewired.graph.out_degree())
    assert dict(planted.graph.in_degree()) == dict(rewired.graph.in_degree())
    assert planted.ground_truth == rewired.ground_truth
    assert planted.describe()['realised_mu'] < 0.45
    assert rewired.describe()['realised_mu'] > 0.8, 'the topology still carries the cover'
    assert not any(u == v for u, v in rewired.graph.edges())


def test_the_topology_is_recorded_only_when_it_is_not_the_default() -> None:
    planted, rewired = _pair()
    assert 'topology' not in planted.params
    assert rewired.params['topology'] == 'random'
    assert 'weight_exponent' not in planted.params


def test_a_random_topology_needs_weights_and_a_known_name() -> None:
    with pytest.raises(ValueError, match='needs weighted=True'):
        generate_lfr(n_nodes=200, mu=0.3, topology='random', seed=1)
    with pytest.raises(ValueError, match='topology must be one of'):
        generate_lfr(n_nodes=200, mu=0.3, weighted=True, topology='shuffled', seed=1)


def test_a_no_spread_channel_has_exactly_two_weights() -> None:
    benchmark = generate_lfr(n_nodes=400, mu=0.3, on=40, weighted=True, weight_mu=0.05,
                             weight_exponent=None, topology='random', seed=3)
    weights = {d['weight'] for *_, d in benchmark.graph.edges(data=True)}

    assert weights == {1.9, 0.1}
    assert benchmark.params['weight_exponent'] is None
    assert benchmark.describe()['weight_contrast'] == pytest.approx(19.0)


def test_a_weight_only_graph_regenerates_from_its_record(tmp_path: Path) -> None:
    """`build_replicates.py` rebuilds from the recorded params, so both options are in them."""
    benchmark = generate_lfr(n_nodes=300, mu=0.3, on=30, weighted=True, weight_mu=0.1,
                             weight_exponent=None, topology='random', min_community=60,
                             max_community=120, seed=11)
    path = benchmark.save(tmp_path / LFR_DIR / 'wo_nl_w10_lfr_rand_on30_om2.json.gz')

    replicates.verify_generator(path, generate_lfr, tmp_path)


@pytest.mark.oslom
@pytest.mark.skipif(not DEFAULT_BINARY.exists(), reason='OSLOM binary not built')
def test_a_clean_weight_only_channel_is_read_by_the_weighted_arm_alone() -> None:
    """The weights-only check of `tests/test_oslom.py`, on the suite's generator.

    With two-valued weights at contrast 99 on five large communities, `-w` finds the planted cover and `-uw` does not.
    """
    benchmark = generate_lfr(n_nodes=1000, mu=0.3, weighted=True, weight_mu=0.01,
                             weight_exponent=None, topology='random', min_community=150,
                             max_community=300, seed=42)
    nodes = sorted(benchmark.graph.nodes())
    scores = {
        arm: _score_against_reference(
            oslom(benchmark.graph, weight=weight, threshold=0.1, seed=42, runs=3, higher_runs=3),
            benchmark.ground_truth, nodes)['omega']
        for arm, weight in (('weighted', 'weight'), ('unweighted', None))
    }
    assert scores['weighted'] > 0.8, scores
    assert scores['unweighted'] < 0.05, scores
