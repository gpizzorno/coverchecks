"""Tests for the cluster harness's method dispatch (`coverchecks/cluster/methods.py`).

The SLPA path is exactly `score_parameter_set`, and every method's result rows have SLPA's columns, so
`collect` and `aggregate` serve every method.
"""

from __future__ import annotations

import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import Any
from unittest import mock

import networkx as nx
import pytest

from coverchecks.benchmarks.lfr import generate_lfr
from coverchecks.cluster.grid import Manifest
from coverchecks.cluster.methods import (
    DEFAULT_STREAM_TIMEOUT,
    DETECTORS,
    TIMEOUT_ENV,
    _OslomStreamDetector,
    run_parameter_set,
)
from coverchecks.consensus import CONSENSUS_GRAPH, consensus_cover
from coverchecks.methods.oslom import DEFAULT_BINARY, UNDIRECTED_BINARY, oslom
from coverchecks.scoring import score_parameter_set

needs_binary = pytest.mark.skipif(
    not DEFAULT_BINARY.exists(),
    reason=f'OSLOM binary not built at {DEFAULT_BINARY} -- run scripts/build_oslom.sh',
)


def _planted(n_nodes: int = 300):
    return generate_lfr(n_nodes=n_nodes, mu=0.3, on=0,
                        min_community=30, max_community=75, seed=42)


def _fast_oslom_params(**overrides: object) -> dict:
    """Return OSLOM settings with run counts low enough for CI and high enough to recover a planted cover."""
    return {'graph_label': 'test', 'threshold': 0.1, 'coverage': 0.5,
            'werw': 'none', 'runs': 3, 'higher_runs': 3, **overrides}


# ---------------------------------------------------------------------------
# the SLPA path
# ---------------------------------------------------------------------------


def test_slpa_delegates_to_the_original_function_unchanged() -> None:
    """`method='slpa'` returns exactly what `score_parameter_set` returns."""
    graph = nx.gnp_random_graph(120, 0.06, seed=3, directed=True)
    params = {'graph_label': 'g', 'threshold': 0.2, 'max_iterations': 20}

    direct = score_parameter_set(graph, params, n_seeds=2, stability_metrics=())
    dispatched = run_parameter_set(graph, params, method='slpa', n_seeds=2,
                                   stability_metrics=())

    direct.pop('communities_list')
    dispatched.pop('communities_list')
    assert direct == dispatched


def test_the_manifest_defaults_to_slpa() -> None:
    """A manifest with no `method` key loads as SLPA."""
    manifest = Manifest(
        dataset='x', graph_label='x', grid={'threshold': [0.1]},
        combinations=[{'graph_label': 'x', 'threshold': 0.1, 'combination_id': 'c0'}],
        n_seeds=1,
    )

    assert manifest.method == 'slpa'


def test_a_manifest_round_trips_the_method(tmp_path) -> None:
    manifest = Manifest(
        dataset='lfr:x', graph_label='x', grid={'threshold': [0.1]},
        combinations=[{'graph_label': 'x', 'threshold': 0.1, 'combination_id': 'c0'}],
        n_seeds=1, method='oslom',
    )
    manifest.save(tmp_path)

    assert Manifest.load(tmp_path).method == 'oslom'


# ---------------------------------------------------------------------------
# the dispatch contract
# ---------------------------------------------------------------------------


def test_an_unknown_method_is_rejected_by_name() -> None:
    with pytest.raises(ValueError, match="unknown method 'walktrap'"):
        run_parameter_set(nx.path_graph(5), {'graph_label': 'g'}, method='walktrap', n_seeds=1)


def test_oslom_is_registered() -> None:
    assert 'oslom' in DETECTORS


@pytest.mark.oslom
@needs_binary
def test_an_oslom_row_has_the_same_shape_as_an_slpa_row() -> None:
    graph = nx.gnp_random_graph(120, 0.06, seed=5, directed=True)

    slpa = run_parameter_set(graph, {'graph_label': 'g', 'threshold': 0.2,
                                     'max_iterations': 20},
                             method='slpa', n_seeds=2, stability_metrics=('omega',))
    oslom_row = run_parameter_set(graph, _fast_oslom_params(),
                                  method='oslom', n_seeds=2, stability_metrics=('omega',))

    # only the echoed input parameters may differ, and SLPA's diagnostics from its size-shaping stage
    # (`pre_filter_*`, `iterations_run`), which OSLOM lacks
    method_specific = {'method', 'threshold', 'max_iterations', 'coverage', 'werw', 'runs',
                       'higher_runs', 'min_community_size', 'max_community_size',
                       'target_size_range', 'use_dlpa_weights', 'iterations_run',
                       'pre_filter_n_communities', 'pre_filter_avg_size',
                       'pre_filter_memberships_per_node', 'pre_filter_overlap_pct'}
    assert set(slpa) - method_specific == set(oslom_row) - method_specific


@pytest.mark.oslom
@needs_binary
def test_oslom_recovers_planted_structure_through_the_harness() -> None:
    benchmark = _planted()

    row = run_parameter_set(benchmark.graph, _fast_oslom_params(), method='oslom',
                            n_seeds=2, ground_truth=benchmark.ground_truth,
                            stability_metrics=())

    assert row['method'] == 'oslom'
    assert row['gt_omega_mean'] > 0.9, f"planted recovery failed: {row['gt_omega_mean']}"


@pytest.mark.oslom
@needs_binary
def test_input_parameters_are_echoed_onto_the_row() -> None:
    graph = nx.gnp_random_graph(100, 0.07, seed=7, directed=True)

    row = run_parameter_set(graph, _fast_oslom_params(coverage=0.7, threshold=0.05),
                            method='oslom', n_seeds=1, stability_metrics=())

    assert row['coverage'] == 0.7
    assert row['threshold'] == 0.05


def test_the_combination_id_is_not_echoed_twice() -> None:
    """`run_slice` sets `combination_id` itself, so the dispatch does not echo it."""
    graph = nx.gnp_random_graph(80, 0.08, seed=9, directed=True)

    row = run_parameter_set(graph, {'graph_label': 'g', 'threshold': 0.2,
                                    'max_iterations': 20, 'combination_id': 'c123'},
                            method='slpa', n_seeds=1, stability_metrics=())

    assert row.get('combination_id') != 'c123' or 'combination_id' not in row


# ---------------------------------------------------------------------------
# consensus clustering
# ---------------------------------------------------------------------------


def test_consensus_is_registered() -> None:
    assert 'consensus' in DETECTORS


def test_the_consensus_detector_survives_pickling() -> None:
    """`_OslomStreamDetector` pickles, as worker processes require.

    A synchronous fake `map_fn` never pickles anything, so the object is pickled directly.
    """
    detector = _OslomStreamDetector({'weighted': True, 'threshold': 0.2})

    restored = pickle.loads(pickle.dumps(detector))

    assert restored.params == detector.params


@pytest.mark.oslom
@needs_binary
def test_consensus_runs_over_a_real_process_pool() -> None:
    """A fake `map_fn` cannot catch pickling failures, unpicklable graph attributes, or a wrong re-import on spawn."""
    graph = nx.gnp_random_graph(120, 0.06, seed=5, directed=True)
    detector = _OslomStreamDetector({'weighted': False})

    with ProcessPoolExecutor(max_workers=2) as pool:
        cover, report = consensus_cover(
            graph, detector, n_runs=2, tau=0.5, max_iterations=1, map_fn=pool.map,
        )

    assert cover
    assert report['n_runs'] == 2


@pytest.mark.oslom
@needs_binary
def test_the_pool_and_sequential_paths_agree() -> None:
    """`SLURM_CPUS_PER_TASK` sets the pool's size but does not change the cover."""
    benchmark = _planted(n_nodes=250)
    params = {'graph_label': 'test', 'n_runs': 3, 'tau': 0.5, 'max_iterations': 2}

    with mock.patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '1'}):
        one = run_parameter_set(benchmark.graph, params, method='consensus', n_seeds=1,
                                ground_truth=benchmark.ground_truth, stability_metrics=())
    with mock.patch.dict(os.environ, {'SLURM_CPUS_PER_TASK': '4'}):
        four = run_parameter_set(benchmark.graph, params, method='consensus', n_seeds=1,
                                 ground_truth=benchmark.ground_truth, stability_metrics=())

    assert one['gt_omega_mean'] == four['gt_omega_mean']
    assert one['detected_n_communities'] == four['detected_n_communities']


@pytest.mark.oslom
@needs_binary
def test_consensus_recovers_planted_structure_through_the_harness() -> None:
    """Consensus keeps a cover that OSLOM already recovers, on a planted graph where the base runs agree."""
    benchmark = _planted(n_nodes=250)

    row = run_parameter_set(
        benchmark.graph,
        {'graph_label': 'test', 'n_runs': 3, 'tau': 0.5, 'max_iterations': 2},
        method='consensus', n_seeds=1, ground_truth=benchmark.ground_truth,
        stability_metrics=(),
    )

    assert row['method'] == 'consensus'
    assert row['gt_omega_mean'] > 0.9, f"consensus damaged the cover: {row['gt_omega_mean']}"


@pytest.mark.oslom
@needs_binary
def test_consensus_echoes_its_parameters_so_the_stream_is_recoverable() -> None:
    benchmark = _planted(n_nodes=200)

    row = run_parameter_set(
        benchmark.graph,
        {'graph_label': 'test', 'n_runs': 2, 'tau': 0.7, 'max_iterations': 1},
        method='consensus', n_seeds=1, stability_metrics=(),
    )

    assert row['n_runs'] == 2
    assert row['tau'] == 0.7


# ---------------------------------------------------------------------------
# the WERW-Kpath settings
# ---------------------------------------------------------------------------


@pytest.mark.oslom
@needs_binary
@pytest.mark.parametrize('arm', ['none', 'reinforced', 'uniform'])
def test_every_werw_arm_runs(arm: str) -> None:
    benchmark = _planted(n_nodes=200)

    row = run_parameter_set(benchmark.graph, _fast_oslom_params(werw=arm), method='oslom',
                            n_seeds=1, ground_truth=benchmark.ground_truth,
                            stability_metrics=())

    assert row['werw'] == arm
    assert row['gt_omega_mean'] >= 0.0


def test_an_unknown_werw_arm_is_rejected() -> None:
    with pytest.raises(ValueError, match='werw must be one of'):
        run_parameter_set(nx.path_graph(20), _fast_oslom_params(werw='magic'),
                          method='oslom', n_seeds=1, stability_metrics=())


# ---------------------------------------------------------------------------
# the input graph's weights
# ---------------------------------------------------------------------------


def test_the_stream_detector_never_reads_the_input_graphs_edge_weights() -> None:
    """`weighted: true` weights the co-association graph only, never the input graph.

    The first iteration runs on the input graph, where weights would start every stream with `oslom -w`,
    which suppresses overlap.
    """
    graph = nx.Graph()
    graph.add_edge(0, 1, weight=5.0)
    detector = _OslomStreamDetector({'weighted': True})

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        detector(graph, 1)

    assert fake.call_args.kwargs['weight'] is None


def test_the_stream_detector_reads_the_consensus_matrixs_weights() -> None:
    matrix = nx.Graph()
    matrix.graph[CONSENSUS_GRAPH] = True
    matrix.add_edge(0, 1, weight=0.9)
    detector = _OslomStreamDetector({'weighted': True})

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        detector(matrix, 1)

    assert fake.call_args.kwargs['weight'] == 'weight'


def test_consensus_base_runs_are_shallow_by_default() -> None:
    """Each base run takes `DEFAULT_BASE_RUNS` for `runs` and `higher_runs`, not OSLOM's own `-r 10 -hr 50`."""
    graph = nx.Graph()
    graph.add_edge(0, 1)

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        _OslomStreamDetector({})(graph, 1)

    assert fake.call_args.kwargs['runs'] == _OslomStreamDetector.DEFAULT_BASE_RUNS
    assert fake.call_args.kwargs['higher_runs'] == _OslomStreamDetector.DEFAULT_BASE_RUNS


def test_base_runs_stay_overridable_from_the_grid() -> None:
    graph = nx.Graph()
    graph.add_edge(0, 1)

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        _OslomStreamDetector({'runs': 7, 'higher_runs': 9})(graph, 1)

    assert fake.call_args.kwargs['runs'] == 7
    assert fake.call_args.kwargs['higher_runs'] == 9


# ---------------------------------------------------------------------------
# the per-call time limit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(('env', 'grid', 'expected'), [
    (None, {}, DEFAULT_STREAM_TIMEOUT),
    ('43200', {}, 43200),
    ('43200', {'timeout': 60}, 60),
])
def test_a_battery_oslom_call_takes_its_limit_from_the_environment(
        monkeypatch: pytest.MonkeyPatch, env: str | None, grid: dict, expected: int) -> None:
    """The grid's `timeout` overrides `TIMEOUT_ENV`, which overrides the default of 5,400 s."""
    if env is None:
        monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(TIMEOUT_ENV, env)
    graph = nx.Graph()
    graph.add_edge(0, 1)

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        DETECTORS['oslom'](graph, {'werw': 'none', **grid}, 1)

    assert fake.call_args.kwargs['timeout'] == expected


def test_consensus_streams_stay_on_the_binary_the_published_runs_used() -> None:
    """Consensus streams stay on `oslom_dir`, which `coverchecks.methods.oslom` uses for directed graphs only.

    The published consensus measurements read the undirected co-association graph through `oslom_dir`, as two
    arcs per edge.
    """
    matrix = nx.Graph()
    matrix.graph[CONSENSUS_GRAPH] = True
    matrix.add_edge(0, 1, weight=0.9)

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        _OslomStreamDetector({'weighted': True})(matrix, 1)

    assert fake.call_args.kwargs['binary'] == DEFAULT_BINARY


def test_the_undirected_flag_lets_the_co_association_graph_reach_oslom_undir() -> None:
    """With `oslom_undir: true` in the grid, the binary follows the graph (`coverchecks.methods.oslom.binary_for`)."""
    matrix = nx.Graph()
    matrix.graph[CONSENSUS_GRAPH] = True
    matrix.add_edge(0, 1, weight=0.9)

    with mock.patch('coverchecks.cluster.methods.oslom', return_value={}) as fake:
        _OslomStreamDetector({'weighted': True, 'oslom_undir': True})(matrix, 1)

    assert fake.call_args.kwargs['binary'] is None


@pytest.mark.oslom
@pytest.mark.skipif(not (DEFAULT_BINARY.exists() and UNDIRECTED_BINARY.exists()),
                    reason='needs oslom_dir and oslom_undir (scripts/build_oslom.sh)')
def test_a_rerun_stream_iterates_on_the_co_association_graph_with_oslom_undir() -> None:
    """A rerun stream's base runs see the directed input, and its iterations the undirected co-association graph."""
    # hard enough that the base runs disagree, so the procedure iterates
    benchmark = generate_lfr(n_nodes=250, mu=0.6, on=0, min_community=30, max_community=75, seed=42)
    params = {'graph_label': 'test', 'n_runs': 4, 'tau': 0.5, 'max_iterations': 2, 'runs': 1,
              'weighted': True, 'oslom_undir': True}
    seen = []

    def spy(graph: nx.Graph | nx.DiGraph, **kwargs: Any) -> dict:
        seen.append((graph.is_directed(), kwargs.get('binary')))
        return oslom(graph, **kwargs)

    with mock.patch('coverchecks.cluster.methods.oslom', side_effect=spy):
        row = run_parameter_set(benchmark.graph, params, method='consensus', n_seeds=1,
                                ground_truth=benchmark.ground_truth, stability_metrics=())

    assert row['oslom_undir'] is True
    assert all(binary is None for _, binary in seen), 'unpinned: the binary follows the graph'
    assert any(directed for directed, _ in seen), 'the base runs see the directed input'
    assert any(not directed for directed, _ in seen), 'the iterations see the co-association graph'
    assert row['gt_omega_mean'] > 0
