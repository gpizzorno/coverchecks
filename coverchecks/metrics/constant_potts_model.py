"""Implementation of the constant Potts model of Traag, Van Dooren, and Nesterov (2011)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import networkx as nx


def cpm_components(graph: nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> tuple[int, int]:
    """Reduce a cover to the two counts used by the constant Potts model to score it.

    The constant Potts model of Traag, Van Dooren, and Nesterov (2011, Eq. 5) is
    `H = -sum_ij (A_ij w_ij - gamma) delta(sigma_i, sigma_j)`. Its quality `-H / m` on a partition
    is `(E - gamma * P) / m`, where

    * `E` is the number of directed edges with ends sharing a community, and
    * `P` is the number of ordered pairs of distinct nodes that share one, `sum_c n_c (n_c - 1)`.

    The `i = j` terms, a constant over partitions of one node set, are left out, and every edge
    counts once (`w_ij = 1`). On an overlapping cover both counts are summed community by community,
    so an edge or a pair inside two shared communities counts twice.

    Returns:
        `(E, P)`.

    """
    edges = pairs = 0
    for members in cover.values():
        inside = set(members)
        pairs += len(inside) * (len(inside) - 1)
        edges += sum(1 for node in inside for target in graph.successors(node) if target in inside and target != node)
    return edges, pairs


def cpm_quality(graph: nx.DiGraph, cover: Mapping[Any, Sequence[Any]], resolution: float) -> float:
    """Return the constant Potts model's quality `(E - resolution * P) / m`, from :func:`cpm_components`."""
    edges, pairs = cpm_components(graph, cover)
    m = graph.number_of_edges()
    return (edges - resolution * pairs) / m if m else 0.0


def cpm_truth_window(truth: tuple[int, int], rivals: Iterable[tuple[int, int]]) -> tuple[float, float]:
    """Return the interval of `gamma` over which the reference cover scores at least every rival under CPM.

    The reference cover scores at least as well as a rival `(E_r, P_r)` exactly when
    `gamma * (P_r - P_t) >= E_r - E_t`, so a coarser rival (`P_r > P_t`) bounds `gamma` below, a finer one
    (`P_r < P_t`) bounds it above, and a rival with the same `P` is outscored at every `gamma` or at none.

    Returns:
        `(low, high)`, empty (`low > high`) when no `gamma` puts the reference cover on top of every rival.

    """
    edges_t, pairs_t = truth
    low, high = 0.0, math.inf
    for edges_r, pairs_r in rivals:
        gain, cost = edges_r - edges_t, pairs_r - pairs_t
        if cost > 0:
            low = max(low, gain / cost)
        elif cost < 0:
            high = min(high, gain / cost)
        elif gain > 0:
            return math.inf, -math.inf
    return low, high
