"""Metrics for size, overlap, density, and temporal statistics of a cover."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import networkx as nx
import numpy as np

from coverchecks.metrics.covers import Cover
from coverchecks.metrics.temporal_cohesion import node_temporal_spans, temporal_cohesion


def cluster_stats(
    graph: nx.Graph | nx.DiGraph,
    communities: Cover,
    node_attrs: Mapping[Any, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute size, density, and temporal statistics for a cover.

    The ``temporal_*`` entries need each entity's ``first_seen`` and ``last_seen``, which a plain
    NetworkX graph does not carry, so they come from `node_attrs` or from node objects exposing
    ``.properties``, and are None when neither supplies them.

    Arguments:
        graph: NetworkX graph the communities were detected on
        communities: Dict mapping community ID -> list of node IDs
        node_attrs: Optional ``{node: {'first_seen', 'last_seen'}}`` mapping for the temporal statistics

    Returns:
        Dict of the statistics. ``cohesion`` is the mean internal arc density, over n(n - 1) possible arcs even on
        an undirected graph, and ``singleton_ratio`` is the number of singleton communities over the total
        number of memberships.

    """
    community_sizes = [len(members) for members in communities.values()]

    n_clusters = len(communities)
    singletons = sum(1 for size in community_sizes if size == 1)
    singleton_ratio = singletons / sum(community_sizes) if community_sizes else 0.0
    size_gini = gini(community_sizes) if community_sizes else 0.0

    spans = node_temporal_spans(graph if node_attrs is None else node_attrs)
    temporal_available = bool(spans)

    # cohesion is the mean internal density
    densities = []
    temporal_metrics: dict[str, list[float]] = {
        'cohesions': [],
        'spans': [],
        'avg_member_spans': [],
        'overlap_ratios': [],
    }
    for members in communities.values():
        if len(members) > 1:
            subgraph = graph.subgraph(members)
            if subgraph.number_of_edges() > 0:
                max_edges = len(members) * (len(members) - 1)  # directed graph
                density = subgraph.number_of_edges() / max_edges if max_edges > 0 else 0.0
                densities.append(density)

            if temporal_available:
                temp_cohesion = temporal_cohesion(members, graph, spans=spans)
                temporal_metrics['cohesions'].append(temp_cohesion['cohesion'])
                temporal_metrics['spans'].append(temp_cohesion['span_days'])
                temporal_metrics['avg_member_spans'].append(temp_cohesion['avg_member_span_days'])
                temporal_metrics['overlap_ratios'].append(temp_cohesion['overlap_ratio'])

    def _mean_or_none(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    cohesion = float(np.mean(densities)) if densities else 0.0

    return {
        'n_clusters': n_clusters,
        'singleton_ratio': singleton_ratio,
        'size_gini': size_gini,
        'cohesion': cohesion,
        'temporal_available': temporal_available,
        'temporal_cohesion': _mean_or_none(temporal_metrics['cohesions']),
        'temporal_span': _mean_or_none(temporal_metrics['spans']),
        'temporal_avg_member_span': _mean_or_none(temporal_metrics['avg_member_spans']),
        'temporal_overlap_ratio': _mean_or_none(temporal_metrics['overlap_ratios']),
        'detected_avg_size': float(np.mean(community_sizes)) if community_sizes else 0.0,
        'detected_max_size': max(community_sizes) if community_sizes else 0,
        'detected_min_size': min(community_sizes) if community_sizes else 0,
    }


def gini(values: list[int]) -> float:
    """Calculate the Gini coefficient of a series of values.

    Returns:
        The Gini coefficient with the small-sample factor n / (n - 1), in [0, 1].

    """
    if not values or len(values) == 1:
        return 0.0

    sorted_values = sorted(values)
    n = len(sorted_values)
    sum_x = float(sum(sorted_values))
    if sum_x == 0.0:
        return 0.0

    # the standard formula, (2 * sum(i * x_i)) / (n * sum_x) - (n + 1) / n
    weighted_sum = float(sum(i * float(x) for i, x in enumerate(sorted_values, start=1)))
    gini = (2.0 * weighted_sum) / (n * sum_x) - (n + 1) / n
    return float(gini * n / (n - 1))  # small-sample factor, so the range is [0, 1]


def cover_shape(cover: Mapping[Any, Sequence[Any]], prefix: str = '') -> dict[str, float]:
    """Summarize a cover's shape: how many communities, how big, and how overlapping.

    Arguments:
        cover: Community ID -> list of node IDs.
        prefix: Prepended to every key with an underscore, e.g. 'pre_filter' or 'gt'.

    Returns:
        Dict of `n_communities`, `avg_size`, `memberships_per_node`, and `overlap_pct` (a percentage).

    """
    p = f'{prefix}_' if prefix else ''
    if not cover:
        return {f'{p}n_communities': 0.0, f'{p}avg_size': 0.0, f'{p}memberships_per_node': 0.0, f'{p}overlap_pct': 0.0}

    sizes = [len(members) for members in cover.values()]
    per_node: dict[Any, int] = {}
    for members in cover.values():
        for node in members:
            per_node[node] = per_node.get(node, 0) + 1
    counts = list(per_node.values()) or [0]

    return {
        f'{p}n_communities': float(len(cover)),
        f'{p}avg_size': float(sum(sizes) / len(sizes)),
        f'{p}memberships_per_node': float(sum(counts) / len(counts)),
        f'{p}overlap_pct': 100.0 * sum(1 for c in counts if c > 1) / len(counts),
    }
