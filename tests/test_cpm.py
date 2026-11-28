"""Tests for the constant Potts model and its window of resolutions (`coverchecks.metrics.constant_potts_model`).

The window is the set of resolutions at which the reference cover scores at least as high as every rival.
"""

from __future__ import annotations

import itertools
import math
import random

import networkx as nx
import pytest

from coverchecks.benchmarks.ring import pairwise_merged, ring_of_cliques
from coverchecks.metrics.constant_potts_model import cpm_components, cpm_quality, cpm_truth_window


def _hamiltonian(graph: nx.DiGraph, partition: dict[int, list[int]], gamma: float) -> float:
    """Return Traag et al.'s Eq. 5, summed literally over ordered pairs of distinct nodes."""
    label = {node: c for c, members in partition.items() for node in members}
    return -sum((graph.has_edge(i, j) - gamma) * (label[i] == label[j])
                for i, j in itertools.permutations(graph.nodes(), 2))


def test_the_quality_is_minus_the_hamiltonian_over_m() -> None:
    graph = nx.gnp_random_graph(30, 0.2, seed=4, directed=True)
    rng = random.Random(4)
    partition: dict[int, list[int]] = {}
    for node in graph:
        partition.setdefault(rng.randrange(4), []).append(node)
    for gamma in (0.0, 0.05, 0.3):
        expected = -_hamiltonian(graph, partition, gamma) / graph.number_of_edges()
        assert cpm_quality(graph, partition, gamma) == pytest.approx(expected)


def test_the_window_is_where_the_truth_wins() -> None:
    graph, truth = ring_of_cliques(6, 4)
    merged = pairwise_merged(truth)
    split = {**{c: m for c, m in truth.items() if c}, 100: truth[0][:2], 101: truth[0][2:]}
    low, high = cpm_truth_window(cpm_components(graph, truth),
                                 [cpm_components(graph, merged), cpm_components(graph, split)])

    assert low < high
    for gamma in (low, (low + high) / 2, high):
        assert cpm_quality(graph, truth, gamma) >= cpm_quality(graph, merged, gamma) - 1e-12
        assert cpm_quality(graph, truth, gamma) >= cpm_quality(graph, split, gamma) - 1e-12
    assert cpm_quality(graph, truth, low * 0.9) < cpm_quality(graph, merged, low * 0.9)
    assert cpm_quality(graph, truth, high * 1.1) < cpm_quality(graph, split, high * 1.1)


def test_on_the_ring_the_threshold_does_not_move_with_its_size() -> None:
    """Merging two 4-cliques gains the two arcs between them and costs 2 x 4 x 4 ordered pairs."""
    thresholds = set()
    for n_cliques in (4, 10, 30):
        graph, truth = ring_of_cliques(n_cliques, 4)
        low, high = cpm_truth_window(cpm_components(graph, truth),
                                     [cpm_components(graph, pairwise_merged(truth))])
        thresholds.add(round(low, 12))
        assert math.isinf(high)
    assert thresholds == {round(2 / 32, 12)}


def test_a_rival_with_equal_pairs_either_always_or_never_loses() -> None:
    assert cpm_truth_window((10, 20), [(9, 20)]) == (0.0, math.inf)
    low, high = cpm_truth_window((10, 20), [(11, 20)])
    assert low > high, 'more internal edges on the same pairs beats the truth at every resolution'
