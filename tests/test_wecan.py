"""Tests for the WECAN wrapper.

WECAN is an R package driven through `Rscript`, so the translation and guard tests always run and the behaviour
tests are skipped unless R has the package (`docs/wecan_setup.md`).

WECAN clusters edges and reports a noise component beside the real clusters, and a wrong `_NOISE_LABEL` raises
nothing but returns a cover with one large, scattered, spurious community.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from coverchecks.methods.wecan import (
    _NOISE_LABEL,
    DEFAULT_RLIB,
    WecanDegenerateWeightsError,
    WecanNotInstalledError,
    _edges_to_communities,
    wecan,
)


def _r_has_wecan() -> bool:
    """Return whether Rscript exists and can load WECAN, gating the behaviour tests.

    The probe resolves the library as the wrapper does, from `$R_LIBS_USER` if set and otherwise from the tools
    folder's `rlib/`, which `scripts/build_wecan_rlib.sh` builds.
    """
    env = dict(os.environ)
    if not env.get('R_LIBS_USER') and DEFAULT_RLIB.is_dir():
        env['R_LIBS_USER'] = str(DEFAULT_RLIB)
    try:
        done = subprocess.run(
            ['Rscript', '--vanilla', '-e',
             'q(status = if (requireNamespace("WECAN", quietly = TRUE)) 0 else 1)'],
            capture_output=True, timeout=120, check=False, env=env,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


needs_r = pytest.mark.skipif(not _r_has_wecan(),
                             reason='R with the WECAN package not available '
                                    '(`bash scripts/build_wecan_rlib.sh` builds it)')


def _weighted_blocks(n_blocks: int = 3, size: int = 12, seed: int = 0) -> nx.DiGraph:
    """Build planted blocks with log-normal weights, the shape WECAN expects."""
    rng = random.Random(seed)
    graph = nx.DiGraph()
    for b in range(n_blocks):
        for i in range(size):
            for j in range(size):
                if i != j:
                    graph.add_edge(b * size + i, b * size + j,
                                   weight=rng.lognormvariate(0.0, 0.4))
    return graph


# ---------------------------------------------------------------------------
# guards on unweighted and degenerate input, which WECAN itself reports badly
# ---------------------------------------------------------------------------


def test_an_unweighted_graph_is_refused_with_an_explanation() -> None:
    """With every weight 1.0 the weight half of the model has nothing to fit.

    Left to R, the fit fails inside igraph with "Cannot create iterator, invalid edge ID".
    """
    with pytest.raises(WecanDegenerateWeightsError, match='standard deviation'):
        wecan(_weighted_blocks(), weight=None)


def test_constant_weights_are_refused_even_when_an_attribute_is_named() -> None:
    graph = _weighted_blocks()
    nx.set_edge_attributes(graph, 2.5, 'weight')

    with pytest.raises(WecanDegenerateWeightsError):
        wecan(graph, weight='weight')


def test_near_constant_weights_are_refused_too() -> None:
    """A spread of 0.0011 already breaks the fit, so the guard is not just on zero."""
    rng = random.Random(1)
    graph = _weighted_blocks()
    for u, v in graph.edges():
        graph[u][v]['weight'] = 1.0 + rng.uniform(-1e-4, 1e-4)

    with pytest.raises(WecanDegenerateWeightsError):
        wecan(graph, weight='weight')


def test_an_edgeless_graph_returns_an_empty_cover() -> None:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(5))

    assert wecan(graph, weight='weight') == {}


def test_a_missing_rscript_points_at_the_setup_doc(monkeypatch: pytest.MonkeyPatch) -> None:
    def _absent(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, 'run', _absent)

    with pytest.raises(WecanNotInstalledError, match=r'wecan_setup\.md'):
        wecan(_weighted_blocks(), weight='weight')


# ---------------------------------------------------------------------------
# edge clustering -> node cover, and the noise label
# ---------------------------------------------------------------------------


def test_a_node_joins_every_community_its_edges_belong_to() -> None:
    """The edge-to-node map of Ahn et al. (2010) is where the overlap comes from."""
    edges = [('a', 'b'), ('b', 'c'), ('c', 'd')]

    cover = _edges_to_communities(edges, [2, 3, 3], drop_noise=False, min_community_size=1)

    assert sorted(cover.values()) == [['a', 'b'], ['b', 'c', 'd']]


def test_label_one_is_dropped_as_noise() -> None:
    """`Z_est == 1` is the model's noise component, never a community (`docs/wecan_setup.md`)."""
    edges = [('a', 'b'), ('c', 'd'), ('d', 'e')]

    cover = _edges_to_communities(edges, [_NOISE_LABEL, 2, 2],
                                  drop_noise=True, min_community_size=1)

    assert sorted(cover.values()) == [['c', 'd', 'e']]


def test_the_highest_label_is_a_real_community_not_noise() -> None:
    """The noise cluster is the lowest label, not the highest.

    Taking `max(clusters)` would discard a real cluster and keep the noise edges.
    """
    edges = [('a', 'b'), ('c', 'd'), ('e', 'f')]

    cover = _edges_to_communities(edges, [_NOISE_LABEL, 2, 3],
                                  drop_noise=True, min_community_size=1)

    assert sorted(cover.values()) == [['c', 'd'], ['e', 'f']]


def test_noise_can_be_kept_when_asked_for() -> None:
    edges = [('a', 'b'), ('c', 'd')]

    cover = _edges_to_communities(edges, [_NOISE_LABEL, 2],
                                  drop_noise=False, min_community_size=1)

    assert sorted(cover.values()) == [['a', 'b'], ['c', 'd']]


def test_an_all_noise_clustering_gives_an_empty_cover() -> None:
    edges = [('a', 'b'), ('c', 'd')]

    assert _edges_to_communities(edges, [_NOISE_LABEL] * 2,
                                 drop_noise=True, min_community_size=1) == {}


def test_min_community_size_filters_the_cover() -> None:
    edges = [('a', 'b'), ('c', 'd'), ('d', 'e'), ('e', 'f')]

    cover = _edges_to_communities(edges, [2, 3, 3, 3], drop_noise=False, min_community_size=3)

    assert sorted(cover.values()) == [['c', 'd', 'e', 'f']]


def test_community_ids_are_contiguous_from_zero() -> None:
    """Labels come back as WECAN's own 1-based indices, and the cover is renumbered."""
    edges = [('a', 'b'), ('c', 'd'), ('e', 'f')]

    cover = _edges_to_communities(edges, [7, 9, 12], drop_noise=False, min_community_size=1)

    assert sorted(cover) == [0, 1, 2]


def test_a_length_mismatch_is_an_error_rather_than_a_silent_truncation() -> None:
    with pytest.raises(RuntimeError, match='2 assignments for 3 edges'):
        _edges_to_communities([('a', 'b'), ('b', 'c'), ('c', 'd')], [2, 3],
                              drop_noise=False, min_community_size=1)


# ---------------------------------------------------------------------------
# what is handed to R
# ---------------------------------------------------------------------------


def _capture_edge_file(monkeypatch: pytest.MonkeyPatch, rows: list[str]) -> None:
    """Stub Rscript to record the edge list it is given and to place every edge in one cluster."""
    real_run = subprocess.run

    def _fake(command: list[str], **kwargs: Any) -> Any:
        edge_file, out_file = Path(command[2]), Path(command[3])
        rows.extend(edge_file.read_text().splitlines())
        clusters = [2] * len(rows)
        out_file.write_text(json.dumps({'clusters': clusters, 'n_clusters': 1}))
        return real_run(['true'], capture_output=True, check=False, **{
            k: v for k, v in kwargs.items() if k in {'timeout'}
        })

    monkeypatch.setattr(subprocess, 'run', _fake)


def test_weights_are_log_transformed_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """`log_weights=True` is the default, and keeps the ELBO finite above about 2,000 edges."""
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=1.0)
    graph.add_edge(1, 2, weight=100.0)
    rows: list[str] = []
    _capture_edge_file(monkeypatch, rows)

    wecan(graph, weight='weight')

    sent = sorted(float(line.split('\t')[2]) for line in rows)
    assert sent == pytest.approx([0.0, 4.60517], abs=1e-4)


def test_raw_weights_are_sent_when_the_transform_is_turned_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=1.0)
    graph.add_edge(1, 2, weight=100.0)
    rows: list[str] = []
    _capture_edge_file(monkeypatch, rows)

    wecan(graph, weight='weight', log_weights=False)

    assert sorted(float(line.split('\t')[2]) for line in rows) == pytest.approx([1.0, 100.0])


def test_self_loops_are_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = nx.DiGraph()
    graph.add_edge(0, 1, weight=1.0)
    graph.add_edge(1, 2, weight=50.0)
    graph.add_edge(2, 2, weight=7.0)
    rows: list[str] = []
    _capture_edge_file(monkeypatch, rows)

    wecan(graph, weight='weight')

    assert len(rows) == 2


def test_node_ids_sent_to_r_are_one_based(monkeypatch: pytest.MonkeyPatch) -> None:
    """R indexes from 1, and igraph's `make_empty_graph(n = max(id))` depends on it."""
    graph = nx.DiGraph()
    graph.add_edge('x', 'y', weight=1.0)
    graph.add_edge('y', 'z', weight=9.0)
    rows: list[str] = []
    _capture_edge_file(monkeypatch, rows)

    wecan(graph, weight='weight')

    ids = {int(token) for line in rows for token in line.split('\t')[:2]}
    assert min(ids) == 1
    assert ids == {1, 2, 3}


# ---------------------------------------------------------------------------
# behaviour, when R has the package
# ---------------------------------------------------------------------------


@pytest.mark.wecan
@needs_r
def test_planted_blocks_produce_a_cover_of_the_original_node_labels() -> None:
    graph = nx.relabel_nodes(_weighted_blocks(), lambda n: f'node-{n}')

    cover = wecan(graph, weight='weight', max_clusters=8, max_iter=50, max_iter_vb=10)

    returned = {node for members in cover.values() for node in members}
    assert returned, 'no communities found on planted blocks'
    assert returned <= set(graph.nodes())
    assert all(isinstance(node, str) for node in returned)


@pytest.mark.wecan
@needs_r
def test_min_community_size_is_enforced_end_to_end() -> None:
    graph = _weighted_blocks()

    cover = wecan(graph, weight='weight', max_clusters=8, min_community_size=5,
                  max_iter=50, max_iter_vb=10)

    assert all(len(members) >= 5 for members in cover.values())
