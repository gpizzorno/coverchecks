"""Tests of the reference-free diagnostics and the weight modes in the cluster harness."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.cluster.methods import DETECTORS, run_parameter_set
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.scoring import detection_view, score_parameter_set

RUNS = Path('runs')
DATA = Path('data')
STEM = 'lfr_mu30_on300_om2'


def _committed(name: str, **match: object) -> dict:
    rows = json.loads((RUNS / name).read_text())
    found = [r for r in rows if r['stem'] == STEM and all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, f'expected one committed row in {name} for {match}, found {len(found)}'
    return found[0]


@pytest.fixture(scope='module')
def planted() -> tuple[nx.Graph | nx.DiGraph, dict | None]:
    name = f'lfr:{STEM}'
    if not (DATA / 'lfr-benchmarks' / f'{STEM}.json.gz').exists():
        pytest.skip('planted suite not present')  # ty: ignore[too-many-positional-arguments]
    return load_dataset(name, data_dir=DATA), load_ground_truth(name, data_dir=DATA)


@pytest.mark.parametrize(('method', 'file', 'params'), [
    ('leiden', 'lfr_leiden_baseline.json', {'resolution': 1.0}),
    ('ego_splitting', 'lfr_egosplit.json',
     {'local': 'components', 'min_community_size': 3, 'resolution': 1.0}),
    ('cd_dawn', 'lfr_cddawn.json', {'rho0': 0.3, 'theta0': 0.4}),
])
def test_the_harness_reproduces_the_committed_baseline_at_seed_42(planted, method, file, params) -> None:
    """The harness reproduces the accuracy `scripts/eval_baselines.py` recorded, to floating-point precision."""
    graph, truth = planted
    committed = _committed(file, **params, **({'seed': 42} if method == 'cd_dawn' else {}))

    row = run_parameter_set(graph, {'graph_label': STEM, **params}, method, n_seeds=1,
                            random_seed_base=42, stability_metrics=(), ground_truth=truth)

    assert row['gt_omega_mean'] == pytest.approx(committed['gt_omega'], abs=1e-12)
    assert row['gt_f1_mean'] == pytest.approx(committed['gt_f1'], abs=1e-12)
    assert row['gt_onmi_mean'] == pytest.approx(committed['gt_onmi'], abs=1e-12)


def test_every_row_carries_the_battery_columns(planted) -> None:
    graph, truth = planted
    row = run_parameter_set(graph, {'graph_label': STEM, 'resolution': 1.0}, 'leiden',
                            n_seeds=3, random_seed_base=42, stability_metrics=('omega', 'onmi_max'),
                            ground_truth=truth)

    for key in ('k', 'k_above_floor', 'debris_pct', 'coverage_pct', 'median_size',
                'largest_share', 'overlap_pct', 'memberships_per_node'):
        assert f'shape_{key}_mean' in row
        assert f'shape_{key}_std' in row
    assert 'dwo_modularity_mean' in row
    assert 'dwo_modularity_w_mean' not in row, 'an unweighted graph has no real-weight reading'
    assert row['omega_boot_low'] <= row['omega_mean'] <= row['omega_boot_high']
    assert row['shape_memberships_per_node_mean'] == pytest.approx(1.0), 'Leiden is a partition'


def test_a_weighted_graph_gets_both_q_dwo_readings_whichever_arm_ran() -> None:
    graph = nx.DiGraph()
    graph.add_weighted_edges_from(
        [(i, j, 5.0) for i in range(6) for j in range(6) if i != j]
        + [(i, j, 5.0) for i in range(6, 12) for j in range(6, 12) if i != j]
        + [(5, 6, 1.0), (6, 5, 1.0)])
    for mode in ('none', 'real', 'constant'):
        row = run_parameter_set(graph, {'graph_label': 'toy', 'resolution': 1.0, 'weights': mode},
                                'leiden', n_seeds=2, random_seed_base=42, stability_metrics=())
        assert 'dwo_modularity_w_mean' in row
        assert 'dwo_modularity_mean' in row
        assert row['weights'] == mode


def test_the_weight_mode_is_what_the_detector_sees() -> None:
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 9.0), (1, 2, 1.0)])

    view, attribute = detection_view(graph, {'weights': 'none'})
    assert attribute is None
    assert not any('weight' in d for *_, d in view.edges(data=True))
    view, attribute = detection_view(graph, {'weights': 'permuted', 'weights_seed': 1})
    assert attribute == 'weight'
    # without the `weights` key, the graph is unchanged and `weight` is honoured
    assert detection_view(graph, {'weight': 'weight'}) == (graph, 'weight')
    assert detection_view(graph, {}) == (graph, None)


def test_werw_and_a_weight_mode_cannot_be_combined() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    with pytest.raises(ValueError, match='separate arms'):
        DETECTORS['oslom'](graph, {'werw': 'uniform', 'weights': 'real'}, 42)


def test_the_slpa_path_strips_weights_for_an_unweighted_arm(monkeypatch) -> None:
    """SLPA reads any `weight` attribute it finds, so the unweighted configuration is given none."""
    from coverchecks import scoring  # noqa: PLC0415

    seen: list[bool] = []

    def fake_slpa(graph, **kwargs):  # noqa: ARG001
        seen.append(any('weight' in d for *_, d in graph.edges(data=True)))
        return {0: list(graph.nodes())}

    monkeypatch.setattr(scoring, 'slpa', fake_slpa)
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 3.0), (1, 2, 4.0), (2, 0, 5.0)])
    base = {'graph_label': 'toy', 'threshold': 0.1, 'max_iterations': 5}

    row = score_parameter_set(graph, {**base, 'weights': 'none'}, n_seeds=1, stability_metrics=())
    score_parameter_set(graph, {**base, 'weights': 'real'}, n_seeds=1, stability_metrics=())

    assert seen == [False, True]
    assert row['weights'] == 'none'
    assert 'dwo_modularity_w_mean' in row, 'measures are scored on the graph as loaded'


# ---------------------------------------------------------------------------
# bundled settings
# ---------------------------------------------------------------------------


def test_bundles_are_flattened_and_kept() -> None:
    from coverchecks.scoring import flatten_arms  # noqa: PLC0415

    params = {'threshold': 0.1,
              'depth_arm': {'runs': 3, 'higher_runs': 3},
              'weight_arm': {'weights': 'permuted', 'weights_seed': 2},
              'size_arm': {'min_community_size': None, 'target_size_range': [30, 100]}}
    flat = flatten_arms(params)

    assert flat['runs'] == 3
    assert flat['higher_runs'] == 3
    assert flat['weights'] == 'permuted'
    assert flat['weights_seed'] == 2
    assert flat['target_size_range'] == (30, 100)
    assert flat['depth_arm'] == {'runs': 3, 'higher_runs': 3}


@pytest.mark.parametrize('params', [
    {'runs': 10, 'depth_arm': {'runs': 3}},
    {'a_arm': {'weights': 'none'}, 'b_arm': {'weights': 'real'}},
])
def test_a_setting_claimed_twice_is_refused(params) -> None:
    from coverchecks.scoring import flatten_arms  # noqa: PLC0415

    with pytest.raises(ValueError, match='also sets'):
        flatten_arms(params)


def test_a_bundled_depth_reaches_oslom(monkeypatch) -> None:
    from coverchecks.cluster import methods  # noqa: PLC0415

    calls: list[dict] = []
    monkeypatch.setattr(methods, 'oslom', lambda graph, **kw: calls.append(kw) or {0: list(graph)})
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0)])

    row = run_parameter_set(graph, {'graph_label': 'toy', 'threshold': 0.1,
                                    'depth_arm': {'runs': 3, 'higher_runs': 3},
                                    'weight_arm': {'weights': 'constant'}},
                            'oslom', n_seeds=2, stability_metrics=())

    assert all(c['runs'] == 3 and c['higher_runs'] == 3 for c in calls)
    assert all(c['weight'] == 'weight' for c in calls)
    assert row['runs'] == 3
    assert row['weights'] == 'constant'
    assert row['depth_arm'] == {'runs': 3, 'higher_runs': 3}
