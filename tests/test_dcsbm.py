"""Tests of the DC-SBM control (`coverchecks/methods/dcsbm.py` and `coverchecks/methods/dcsbm_fit.py`).

The oracle is graph-tool itself, through a reference script that rebuilds the graph one edge at a time, fits the same
model at the same seed on one thread, and reads the groups vertex by vertex. The wrapper must give the same partition
and description length, which checks its conversion, direction, node order, and mapping of a setting onto graph-tool's
call.

Tests that need graph-tool skip without its environment (`bash scripts/build_graph_tool_env.sh`). Where it is
installed, run them with `-rs`, and expect no skips.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.cluster.methods import DETECTORS, run_parameter_set
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.methods import dcsbm
from coverchecks.methods.dcsbm import (
    DEFAULT_ENV,
    GRAPH_TOOL_VERSION,
    MODELS,
    PYTHON_VARIABLE,
    GraphToolUnavailableError,
    dcsbm_partition,
    graph_tool_python,
)

DATASET = 'lfr:lfr_mu30_on300_om2'
ROOT = Path(__file__).parent.parent
needs_data = pytest.mark.skipif(not (ROOT / 'data/lfr-benchmarks/lfr_mu30_on300_om2.json.gz').exists(),
                                reason='LFR benchmarks not built -- run scripts/build_lfr.py')


def _graph_tool() -> bool:
    try:
        graph_tool_python()
    except GraphToolUnavailableError:
        return False
    return True


needs_graph_tool = pytest.mark.skipif(not _graph_tool(),
                                      reason='no graph-tool environment -- bash scripts/build_graph_tool_env.sh')

# the reference fit, the same model at the same seed, built and read by code other than the wrapper's
_REFERENCE = """
import json, sys
import graph_tool.all as gt
edge_file, model, seed, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
gt.openmp_set_num_threads(1)
gt.seed_rng(seed)
g = gt.Graph(directed=kind == 'directed')
g.add_vertex(n)
for line in open(edge_file):
    if line.strip():
        u, v = map(int, line.split())
        g.add_edge(g.vertex(u), g.vertex(v))
if model == 'flat':
    state = gt.minimize_blockmodel_dl(g, state=gt.BlockState, state_args=dict(deg_corr=True))
    lowest = state
else:
    state = gt.minimize_nested_blockmodel_dl(g, base_state=gt.BlockState, base_state_args=dict(deg_corr=True))
    lowest = state.get_levels()[0]
blocks = lowest.get_blocks()
print(json.dumps({'blocks': [int(blocks[v]) for v in g.vertices()], 'dl': state.entropy()}))
"""


def _groups(cover: dict[int, list]) -> set[frozenset]:
    return {frozenset(members) for members in cover.values()}


def _by_reference(graph: nx.Graph | nx.DiGraph, tmp_path: Path, model: str, seed: int) -> tuple[set[frozenset], float]:
    """Fit `graph` by the reference script in the wrapper's node order, and return the groups and description length."""
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    edge_file = tmp_path / f'{model}_{seed}.edges'
    edge_file.write_text(''.join(f'{index[u]} {index[v]}\n' for u, v in graph.edges()))
    env = {**os.environ, 'OMP_NUM_THREADS': '1'}
    out = subprocess.run(
        [str(graph_tool_python()), '-I', '-c', _REFERENCE, str(edge_file), model, str(seed),
         'directed' if graph.is_directed() else 'undirected', str(len(nodes))],
        capture_output=True, text=True, check=True, env=env).stdout
    record = json.loads(out.strip().splitlines()[-1])
    groups: dict[int, set] = {}
    for node, block in zip(nodes, record['blocks'], strict=True):
        groups.setdefault(block, set()).add(node)
    return {frozenset(members) for members in groups.values()}, record['dl']


def _small_directed() -> nx.DiGraph:
    graph = nx.DiGraph(nx.gnp_random_graph(60, 0.08, seed=3, directed=True))
    graph.add_node('isolated')
    return graph


@needs_graph_tool
@pytest.mark.parametrize('model', MODELS)
def test_the_wrapper_reproduces_graph_tools_own_fit(tmp_path, model) -> None:
    for graph, seed in ((_small_directed(), 42), (nx.karate_club_graph(), 7)):
        cover = dcsbm_partition(graph, model=model, seed=seed)
        groups, dl = _by_reference(graph, tmp_path, model, seed)
        assert _groups(cover) == groups
        assert cover.notes['dcsbm_dl'] == pytest.approx(dl, rel=1e-12)


@needs_graph_tool
@needs_data
@pytest.mark.parametrize('model', MODELS)
def test_the_wrapper_reproduces_graph_tools_own_fit_on_a_planted_graph(tmp_path, model) -> None:
    graph = load_dataset(DATASET, 'data')
    cover = dcsbm_partition(graph, model=model, seed=42)
    groups, dl = _by_reference(graph, tmp_path, model, 42)
    assert _groups(cover) == groups
    assert cover.notes['dcsbm_dl'] == pytest.approx(dl, rel=1e-12)


@needs_graph_tool
def test_every_node_is_placed_once_even_without_arcs() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4)])
    graph.add_node('alone')
    for model in MODELS:
        placed = [node for members in dcsbm_partition(graph, model=model, seed=1).values() for node in members]
        assert sorted(placed, key=repr) == sorted([0, 1, 2, 3, 4, 'alone'], key=repr)
    assert dcsbm_partition(nx.DiGraph(), model='flat', seed=1) == {}


@needs_graph_tool
def test_a_seed_repeats_exactly() -> None:
    graph = nx.DiGraph(nx.gnp_random_graph(80, 0.06, seed=11, directed=True))
    for model in MODELS:
        first, second = (dcsbm_partition(graph, model=model, seed=5) for _ in range(2))
        assert _groups(first) == _groups(second)
        assert first.notes['dcsbm_dl'] == second.notes['dcsbm_dl']


@needs_graph_tool
@needs_data
def test_another_seed_gives_another_fit_on_a_planted_graph() -> None:
    graph = load_dataset(DATASET, 'data')
    assert _groups(dcsbm_partition(graph, model='flat', seed=42)) != _groups(
        dcsbm_partition(graph, model='flat', seed=43))


def test_settings_are_checked() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2)])
    with pytest.raises(ValueError, match='unknown DC-SBM model'):
        dcsbm_partition(graph, model='hierarchical', seed=1)
    with pytest.raises(ValueError, match='non-negative seed'):
        dcsbm_partition(graph, model='flat', seed=-1)
    detector = DETECTORS['dcsbm']
    with pytest.raises(ValueError, match='needs a model'):
        detector(graph, {}, 1)
    with pytest.raises(ValueError, match='unweighted'):
        detector(graph, {'model': 'flat', 'weights': 'constant'}, 1)


def test_a_missing_interpreter_is_reported(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(PYTHON_VARIABLE, str(tmp_path / 'absent' / 'python'))
    with pytest.raises(GraphToolUnavailableError, match=r'build_graph_tool_env\.sh') as raised:
        dcsbm_partition(nx.DiGraph([(0, 1)]), model='flat', seed=1)
    assert str(tmp_path / 'absent') in str(raised.value)


@needs_graph_tool
def test_another_graph_tool_version_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(dcsbm, 'GRAPH_TOOL_VERSION', '0.0')
    with pytest.raises(GraphToolUnavailableError, match=r'pinned to graph-tool 0\.0'):
        dcsbm_partition(nx.DiGraph([(0, 1), (1, 2)]), model='flat', seed=1)


@needs_graph_tool
@needs_data
def test_the_harness_runs_the_dcsbm_and_records_its_description_length() -> None:
    graph = load_dataset(DATASET, 'data')
    truth = load_ground_truth(DATASET, 'data')
    row = run_parameter_set(graph, {'model': 'flat', 'graph_label': 'test'}, 'dcsbm', n_seeds=2, ground_truth=truth,
                            stability_metrics=('omega',))
    assert row['method'] == 'dcsbm'
    assert row['model'] == 'flat'
    assert row['overlap_mean'] == 0.0, 'a partition places no node twice'
    assert 0.3 < row['gt_omega_mean'] < 0.9
    assert 0 < row['dcsbm_dl_min'] <= row['dcsbm_dl_mean'] <= row['dcsbm_dl_max']
    assert row['dcsbm_seconds_mean'] > 0
    assert len(row['communities_list']) == 2


def test_the_build_script_installs_what_the_wrapper_runs() -> None:
    script = (ROOT / 'scripts' / 'build_graph_tool_env.sh').read_text()
    assert '$HOME/.conda/envs/coverchecks-graph-tool' in script
    assert Path.home() / '.conda' / 'envs' / 'coverchecks-graph-tool' == DEFAULT_ENV
    # the script reads the version from the module with this pattern
    module = (ROOT / 'coverchecks' / 'methods' / 'dcsbm.py').read_text()
    assert re.findall(r"^GRAPH_TOOL_VERSION = '(.*)'$", module, flags=re.MULTILINE) == [GRAPH_TOOL_VERSION]
    assert "s/^GRAPH_TOOL_VERSION = '\\(.*\\)'$/\\1/p" in script
    # on linux-64 the script installs a fixed list without a solve, since mamba 1.5.3 to 1.5.9 names the CPU
    # `x86_64-v4` where conda-forge expects `x86_64_v4`
    # the list holds the pinned version's generic level-1 build, which runs on every x86-64 node, and only exact
    # conda-forge packages
    listing = ROOT / 'scripts' / 'graph_tool_env.linux-64.txt'
    assert 'LOCK=scripts/graph_tool_env.linux-64.txt' in script
    assert '--file "$LOCK"' in script
    lines = [line for line in listing.read_text().splitlines() if line and not line.startswith('#')]
    assert lines[0] == '@EXPLICIT'
    packages = [re.fullmatch(r'https://conda\.anaconda\.org/conda-forge/(?:linux-64|noarch)/(.+)\.conda#[0-9a-f]{32}', line)
                for line in lines[1:]]
    assert all(packages)
    names = [package.group(1) for package in packages if package]
    assert len(names) == len(set(names)) == 46
    assert [name for name in names if name.startswith('graph-tool')] == \
        [f'graph-tool-base-{GRAPH_TOOL_VERSION}-py312hf02e996_100']
    assert [name for name in names if name.startswith('python-3')] == ['python-3.12.16-h5f976f7_0_cpython']


def test_the_fit_script_imports_nothing_from_coverchecks() -> None:
    # graph-tool's environment does not have this package
    tree = ast.parse((ROOT / 'coverchecks' / 'methods' / 'dcsbm_fit.py').read_text())
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {name for name in imported if name.split('.')[0] == 'coverchecks'}
