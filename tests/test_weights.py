"""Tests for the four views of a graph's edge weights (`coverchecks.weights`).

The tests check the edge list `coverchecks.methods.oslom` writes for OSLOM, not only the attribute on the graph, since
weights that never reach the method give the same table as weights that do not help.
"""

from __future__ import annotations

import importlib.util
from collections import Counter
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.methods.oslom import _write_edgelist
from coverchecks.weights import (
    WEIGHT_MODES,
    constant_weights,
    permute_weights,
    strip_weights,
    weight_view,
)


@pytest.fixture
def weighted() -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 1.0), (2, 0, 3.0), (2, 3, 7.0), (3, 0, 2.0)])
    graph.graph['label'] = 'toy'
    return graph


def _oslom_input(graph: nx.DiGraph, weight: str | None, tmp_path: Path) -> list[str]:
    """Return the lines of the edge list OSLOM would read for this graph and weight argument."""
    index = {node: i for i, node in enumerate(sorted(graph.nodes()))}
    path = tmp_path / 'network.dat'
    _write_edgelist(graph, path, weight, index)
    return path.read_text().splitlines()


def test_constant_weights_reach_the_weighted_code_path_as_ones(weighted, tmp_path) -> None:
    view, attribute = weight_view(weighted, 'constant')
    lines = _oslom_input(view, attribute, tmp_path)

    assert attribute == 'weight'
    assert len(lines) == weighted.number_of_edges()
    assert all(float(line.split('\t')[2]) == 1.0 for line in lines)


def test_the_unweighted_arm_is_identical_under_every_control(weighted, tmp_path) -> None:
    """The controls act on the weighted configuration only, so stripping gives the same input each time."""
    ordinary = _oslom_input(strip_weights(weighted), None, tmp_path)
    for control in (constant_weights(weighted), permute_weights(weighted, 3)):
        assert _oslom_input(strip_weights(control), None, tmp_path) == ordinary


def test_permutation_keeps_the_multiset_and_moves_the_weights(weighted) -> None:
    view, attribute = weight_view(weighted, 'permuted', seed=11)
    before = {(u, v): d['weight'] for u, v, d in weighted.edges(data=True)}
    after = {(u, v): d['weight'] for u, v, d in view.edges(data=True)}

    assert attribute == 'weight'
    assert set(before) == set(after)
    assert Counter(before.values()) == Counter(after.values())
    assert before != after


def test_constant_weights_are_given_to_edges_that_had_none() -> None:
    """Unlike the permutation, the flat channel is complete, so the weighted path always runs."""
    plain = nx.DiGraph([(0, 1), (1, 2)])
    flat = constant_weights(plain)

    assert all(d['weight'] == 1.0 for _, _, d in flat.edges(data=True))


def test_none_strips_and_real_returns_the_graph_itself(weighted) -> None:
    stripped, attribute = weight_view(weighted, 'none')
    assert attribute is None
    assert not any('weight' in d for _, _, d in stripped.edges(data=True))

    same, attribute = weight_view(weighted, 'real')
    assert same is weighted
    assert attribute == 'weight'


@pytest.mark.parametrize(('mode', 'seed', 'match'), [
    ('bogus', None, 'must be one of'),
    ('permuted', None, 'takes a permutation seed'),
    ('constant', 4, 'takes no permutation seed'),
    ('real', 4, 'takes no permutation seed'),
])
def test_a_malformed_view_is_refused(weighted, mode, seed, match) -> None:
    with pytest.raises(ValueError, match=match):
        weight_view(weighted, mode, seed=seed)


def test_every_mode_is_covered() -> None:
    assert set(WEIGHT_MODES) == {'none', 'real', 'permuted', 'constant'}


# ---------------------------------------------------------------------------
# the diagnostics script's flag
# ---------------------------------------------------------------------------

_SPEC = importlib.util.spec_from_file_location(
    'eval_diagnostics', Path(__file__).parent.parent / 'scripts' / 'eval_diagnostics.py')
assert _SPEC is not None
assert _SPEC.loader is not None
diagnostics_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diagnostics_script)


def test_the_diagnostics_loader_flattens_the_weights_when_asked(weighted, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(diagnostics_script, 'load_dataset', lambda *a, **k: weighted)  # noqa: ARG005

    flat = diagnostics_script._load_graph('toy', tmp_path, {}, None, constant=True)  # noqa: SLF001
    plain = diagnostics_script._load_graph('toy', tmp_path, {}, None)  # noqa: SLF001

    assert all(d['weight'] == 1.0 for _, _, d in flat.edges(data=True))
    assert plain is weighted


@pytest.mark.parametrize('mode', ['none', 'permuted', 'constant'])
def test_an_undirected_graph_stays_undirected(mode) -> None:
    graph = nx.Graph()
    graph.add_weighted_edges_from([(0, 1, 2.0), (1, 2, 3.0), (2, 0, 4.0)])
    view, _ = weight_view(graph, mode, seed=1 if mode == 'permuted' else None)

    assert not view.is_directed()
    assert set(map(frozenset, view.edges())) == set(map(frozenset, graph.edges()))


def test_none_on_an_unweighted_graph_is_the_graph_itself() -> None:
    """The graph is not copied, since rebuilding reorders predecessor lists and ego-splitting depends on the order."""
    plain = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    view, attribute = weight_view(plain, 'none')

    assert view is plain
    assert attribute is None
