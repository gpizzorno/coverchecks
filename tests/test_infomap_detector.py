"""Tests for Infomap, a control beside the partition baseline (`coverchecks/methods/infomap_detector.py`).

The oracle is the authors' own command-line binary, `infomap`, which the pinned package installs beside its Python
binding. Given the same links in Pajek form and the options that :func:`infomap_options` writes, it returns the same
partition as the wrapper, module for module.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from coverchecks.cluster.methods import run_parameter_set
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.methods.infomap_detector import infomap_options, infomap_partition

DATASET = 'lfr:lfr_mu30_on300_om2'
needs_data = pytest.mark.skipif(not Path('data/lfr-benchmarks/lfr_mu30_on300_om2.json.gz').exists(),
                                reason='LFR benchmarks not built -- run scripts/build_lfr.py')
needs_cli = pytest.mark.skipif(shutil.which('infomap') is None, reason='the infomap package installs no program here')


def _modules(cover: dict[int, list]) -> set[frozenset]:
    return {frozenset(members) for members in cover.values()}


def _by_binary(graph: nx.Graph | nx.DiGraph, tmp_path: Path, *, markov_time: float, num_trials: int,
                seed: int, **walk: bool) -> set[frozenset]:
    """Run the authors' binary on `graph` written as Pajek, in the wrapper's node order, and read its partition."""
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    lines = [f'*Vertices {len(nodes)}', *(f'{i + 1} "{i}"' for i in range(len(nodes))),
             '*Arcs' if graph.is_directed() else '*Edges',
             *(f'{index[u] + 1} {index[v] + 1} 1' for u, v in graph.edges())]
    net = tmp_path / 'graph.net'
    net.write_text('\n'.join(lines) + '\n')
    options = infomap_options(directed=graph.is_directed(), markov_time=markov_time, num_trials=num_trials,
                              seed=seed, **walk)
    subprocess.run(['infomap', str(net), str(tmp_path), '--clu', *shlex.split(options)], check=True)
    modules: dict[int, set] = {}
    for line in (tmp_path / 'graph.clu').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        node_id, module = line.split()[:2]
        modules.setdefault(int(module), set()).add(nodes[int(node_id) - 1])
    return {frozenset(members) for members in modules.values()}


@needs_cli
@pytest.mark.parametrize(('markov_time', 'num_trials', 'seed'), [(1.0, 1, 42), (0.5, 10, 43), (2.0, 3, 44)])
def test_the_wrapper_reproduces_the_authors_program(tmp_path, markov_time, num_trials, seed) -> None:
    directed = nx.DiGraph(nx.gnp_random_graph(60, 0.08, seed=3, directed=True))
    directed.add_node('isolated')
    for graph, name in ((directed, 'directed'), (nx.karate_club_graph(), 'undirected')):
        work = tmp_path / name
        work.mkdir()
        ours = _modules(infomap_partition(graph, markov_time=markov_time, num_trials=num_trials, seed=seed))
        assert ours == _by_binary(graph, work, markov_time=markov_time, num_trials=num_trials, seed=seed), name


@needs_cli
@needs_data
def test_the_wrapper_reproduces_the_authors_program_on_a_planted_graph(tmp_path) -> None:
    graph = load_dataset(DATASET, 'data')
    for markov_time, seed in ((1.0, 42), (0.8, 45)):
        work = tmp_path / str(seed)
        work.mkdir()
        ours = _modules(infomap_partition(graph, markov_time=markov_time, num_trials=10, seed=seed))
        assert ours == _by_binary(graph, work, markov_time=markov_time, num_trials=10, seed=seed)


# Rosvall and Bergstrom's walk, which teleports to nodes and counts the jumps in the description length
PUBLISHED_WALK: dict[str, Any] = {'to_nodes': True, 'recorded_teleportation': True}


@needs_cli
@pytest.mark.parametrize('walk', [PUBLISHED_WALK, {'to_nodes': True}], ids=['nodes-recorded', 'nodes'])
@pytest.mark.parametrize(('markov_time', 'num_trials', 'seed'), [(1.0, 1, 42), (0.5, 10, 43), (2.0, 3, 44)])
def test_the_wrapper_reproduces_the_authors_program_teleporting_to_nodes(tmp_path, walk, markov_time, num_trials,
                                                                         seed) -> None:
    """The two walk options reach the binary as its `--to-nodes` and `--recorded-teleportation`."""
    graph = nx.DiGraph(nx.gnp_random_graph(60, 0.08, seed=3, directed=True))
    graph.add_node('isolated')
    ours = _modules(infomap_partition(graph, markov_time=markov_time, num_trials=num_trials, seed=seed, **walk))
    assert ours == _by_binary(graph, tmp_path, markov_time=markov_time, num_trials=num_trials, seed=seed, **walk)


@needs_cli
@needs_data
def test_the_published_walk_reproduces_the_authors_program_on_a_planted_graph(tmp_path) -> None:
    graph = load_dataset(DATASET, 'data')
    for markov_time, seed in ((1.0, 42), (0.8, 45)):
        work = tmp_path / str(seed)
        work.mkdir()
        ours = _modules(infomap_partition(graph, markov_time=markov_time, num_trials=10, seed=seed, **PUBLISHED_WALK))
        assert ours == _by_binary(graph, work, markov_time=markov_time, num_trials=10, seed=seed, **PUBLISHED_WALK)


@needs_data
def test_the_walk_is_a_setting_the_harness_passes_on() -> None:
    """A config's `to_nodes` and `recorded_teleportation` change what runs, and their absence is the default walk."""
    graph = load_dataset(DATASET, 'data')
    truth = load_ground_truth(DATASET, 'data')
    base = {'markov_time': 1.0, 'num_trials': 1, 'graph_label': 'test'}
    rows = [run_parameter_set(graph, {**base, **walk}, 'infomap', n_seeds=2, ground_truth=truth,
                              stability_metrics=('omega',)) for walk in ({}, PUBLISHED_WALK)]
    direct = [_modules(infomap_partition(graph, seed=42, **walk)) for walk in ({}, PUBLISHED_WALK)]
    assert direct[0] != direct[1], 'the two walks part on this graph'
    for row, cover in zip(rows, direct, strict=True):
        first = {frozenset(n for n, cs in row['communities_list'][0].items() if c in cs)
                 for c in {c for cs in row['communities_list'][0].values() for c in cs}}
        assert first == cover


def test_every_node_is_placed_once_even_without_links() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4)])
    graph.add_node(9)
    cover = infomap_partition(graph, seed=7)
    placed = [node for members in cover.values() for node in members]
    assert sorted(placed) == [0, 1, 2, 3, 4, 9]
    assert [9] in cover.values()


def test_a_repeat_at_the_same_seed_is_identical_and_settings_are_checked() -> None:
    graph = nx.DiGraph(nx.gnp_random_graph(80, 0.06, seed=11, directed=True))
    assert _modules(infomap_partition(graph, seed=5)) == _modules(infomap_partition(graph, seed=5))
    with pytest.raises(ValueError, match='positive'):
        infomap_partition(graph, seed=0)
    with pytest.raises(ValueError, match='positive'):
        infomap_partition(graph, seed=1, markov_time=0)


@needs_data
def test_the_harness_runs_infomap_and_scores_it() -> None:
    graph = load_dataset(DATASET, 'data')
    truth = load_ground_truth(DATASET, 'data')
    row = run_parameter_set(graph, {'markov_time': 1.0, 'num_trials': 1, 'graph_label': 'test'}, 'infomap',
                            n_seeds=2, ground_truth=truth, stability_metrics=('omega',))
    assert row['method'] == 'infomap'
    assert row['overlap_mean'] == 0.0, 'a partition places no node twice'
    assert 0.4 < row['gt_omega_mean'] < 1.0
    assert len(row['communities_list']) == 2
