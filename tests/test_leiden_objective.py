"""Tests for the partition baseline's objective and resolution grid (criteria paper, Section 3.5).

Leiden optimizes the Reichardt--Bornholdt configuration-model objective in leidenalg's directed form, which at
resolution one is the directed modularity Q_d, and resolutions 0.5 to 2.0 are swept.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import random
from pathlib import Path

import igraph as ig
import leidenalg
import networkx as nx

from coverchecks.methods import ego_splitting
from coverchecks.metrics.directed_modularity import directed_modularity

ROOT = Path(__file__).resolve().parents[1]


def _baselines():
    spec = importlib.util.spec_from_file_location('eval_baselines', ROOT / 'scripts' / 'eval_baselines.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_baseline_optimizes_the_rb_configuration_objective() -> None:
    assert 'leidenalg.RBConfigurationVertexPartition' in inspect.getsource(ego_splitting._leiden)  # noqa: SLF001


def test_at_resolution_one_the_objective_is_directed_modularity() -> None:
    graph = nx.gnp_random_graph(150, 0.05, seed=7, directed=True)
    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    directed = ig.Graph(n=len(nodes), edges=[(index[u], index[v]) for u, v in graph.edges()], directed=True)
    rng = random.Random(3)
    membership = [rng.randrange(7) for _ in nodes]
    partition = leidenalg.RBConfigurationVertexPartition(directed, initial_membership=membership,
                                                         resolution_parameter=1.0)
    cover: dict[int, list[int]] = {}
    for node, community in zip(nodes, membership, strict=True):
        cover.setdefault(community, []).append(node)
    assert abs(partition.quality() / directed.ecount() - directed_modularity(graph, cover)) < 1e-12


def test_leiden_sweeps_nine_resolutions_from_half_to_eight() -> None:
    grid = _baselines().SUITES['Leiden'][1]
    assert sorted(setting['resolution'] for setting in grid) == [0.5, 1.0, 1.5, 2.0]
    # the comparison pools this grid with its continuation past the top (`pext_`)
    extension = {resolution for manifest in (ROOT / 'runs').glob('pext_leiden_*/manifest.json')
                 for resolution in json.loads(manifest.read_text())['grid']['resolution']}
    assert sorted(extension) == [2.5, 3.0, 4.0, 6.0, 8.0]
