"""Ring of cliques (Fortunato and Barthelemy, 2007)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import networkx as nx

# nodes per clique
CLIQUE_SIZE = 4


def ring_of_cliques(n_cliques: int, clique_size: int = CLIQUE_SIZE) -> tuple[nx.DiGraph, dict[int, list[str]]]:
    """Build a ring of cliques joined by single reciprocal edges.

    Each clique is complete in both directions, and consecutive cliques, the last with the first,
    are joined by one reciprocal edge between their first nodes.

    Arguments:
        n_cliques: the number of cliques in the ring, an even number.
        clique_size: nodes per clique.

    Returns:
        The graph, and the reference cover as community id -> node ids.

    Raises:
        ValueError: if fewer than three cliques are requested, or the count is odd.

    """
    if n_cliques < 3:  # noqa: PLR2004
        msg = f'a ring needs at least three cliques, got {n_cliques}'
        raise ValueError(msg)
    if n_cliques % 2:
        # `pairwise_merged` cannot fuse the cliques of an odd ring in pairs
        msg = f'n_cliques must be even so the ring can be merged pairwise, got {n_cliques}'
        raise ValueError(msg)

    graph = nx.DiGraph()
    cover: dict[int, list[str]] = {}
    for index in range(n_cliques):
        nodes = [f'{index}_{i}' for i in range(clique_size)]
        cover[index] = nodes
        graph.add_edges_from((u, v) for u in nodes for v in nodes if u != v)
    for index in range(n_cliques):
        source, target = cover[index][0], cover[(index + 1) % n_cliques][0]
        graph.add_edge(source, target)
        graph.add_edge(target, source)
    return graph, cover


def pairwise_merged(cover: Mapping[Any, list[Any]]) -> dict[int, list[Any]]:
    """Fuse adjacent communities in pairs, halving the count.

    Arguments:
        cover: the reference cover, keyed by consecutive integers.

    Returns:
        A cover with half as many communities, each the union of two adjacent ones.

    Raises:
        ValueError: if the cover has an odd number of communities.

    """
    if len(cover) % 2:
        msg = f'a cover of {len(cover)} communities cannot be fused in pairs'
        raise ValueError(msg)
    keys = sorted(cover)
    return {index: cover[keys[2 * index]] + cover[keys[2 * index + 1]] for index in range(len(keys) // 2)}
