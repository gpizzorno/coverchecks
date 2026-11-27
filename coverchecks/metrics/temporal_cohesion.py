"""Metrics for measuring the temporal spans of entities, and the temporal cohesion of a community."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import networkx as nx
import numpy as np


def node_temporal_spans(
    source: nx.Graph | nx.DiGraph | Mapping[Any, Mapping[str, Any]],
) -> dict[Any, tuple[float, float]]:
    """Index ``{node_id: (first_seen, last_seen)}`` for entities carrying both bounds.

    An entity is kept only when both bounds are present and ``last_seen >= first_seen``.

    Arguments:
        source: A ``{node: {'first_seen': ts, 'last_seen': ts}}`` mapping, or a graph of node objects
            exposing ``.id`` and ``.properties``

    Returns:
        ``{node_id: (first_seen, last_seen)}``, restricted to entities with a usable pair

    """
    if isinstance(source, Mapping):
        items: Iterable[tuple[Any, Any]] = source.items()
    else:
        items = ((getattr(node, 'id', node), getattr(node, 'properties', None)) for node in source.nodes())

    spans: dict[Any, tuple[float, float]] = {}
    for node_id, properties in items:
        if not isinstance(properties, Mapping):
            continue
        first, last = properties.get('first_seen'), properties.get('last_seen')
        if first is None or last is None:
            continue
        first, last = float(first), float(last)
        if last >= first:
            spans[node_id] = (first, last)
    return spans


def temporal_cohesion(
    community_members: Sequence[Any],
    source: nx.Graph | nx.DiGraph | Mapping[Any, Mapping[str, Any]],
    spans: Mapping[Any, tuple[float, float]] | None = None,
) -> dict[str, float]:
    """Calculate temporal cohesion metrics for one community.

    ``cohesion`` is the mean member span over the community's total span. Building the span index
    scans `source`, so a caller scoring a whole cover passes a prebuilt `spans`.

    Arguments:
        community_members: Entity IDs in the community
        source: Node-attribute mapping, or a graph of node objects exposing ``.id`` and ``.properties``
        spans: Prebuilt ``{node_id: (first, last)}`` index, built from `source` when omitted

    Returns:
        ``{'cohesion', 'span_days', 'avg_member_span_days', 'overlap_ratio', 'n_dated'}``, with spans
        in days from timestamps in seconds and ``n_dated`` the members carrying a usable pair, and all
        zero when none does.

    """
    index = node_temporal_spans(source) if spans is None else spans
    member_spans = [index[member] for member in community_members if member in index]

    if not member_spans:
        return {
            'cohesion': 0.0,
            'span_days': 0.0,
            'avg_member_span_days': 0.0,
            'overlap_ratio': 0.0,
            'n_dated': 0,
        }

    community_start = min(first for first, _ in member_spans)
    community_end = max(last for _, last in member_spans)
    community_span = community_end - community_start
    avg_member_span = float(np.mean([last - first for first, last in member_spans]))

    overlaps = [
        pairwise_node_temporal_overlap(first_a, last_a, first_b, last_b)
        for i, (first_a, last_a) in enumerate(member_spans)
        for first_b, last_b in member_spans[i + 1 :]
    ]

    return {
        'cohesion': avg_member_span / community_span if community_span > 0 else 0.0,
        'span_days': community_span / 86400,
        'avg_member_span_days': avg_member_span / 86400,
        'overlap_ratio': float(np.mean(overlaps)) if overlaps else 0.0,
        'n_dated': len(member_spans),
    }


def pairwise_node_temporal_overlap(
    n1_first: float | None,
    n1_last: float | None,
    n2_first: float | None,
    n2_last: float | None,
) -> float:
    """Calculate the temporal overlap of two entities, their shared span over their joint span.

    Returns:
        The overlap in [0, 1], 0.0 when any bound is missing.

    """
    if n1_first is None or n1_last is None or n2_first is None or n2_last is None:
        return 0.0

    overlap_start = max(n1_first, n2_first)
    overlap_end = min(n1_last, n2_last)
    overlap = max(0, overlap_end - overlap_start)

    union_start = min(n1_first, n2_first)
    union_end = max(n1_last, n2_last)
    union = union_end - union_start

    return overlap / union if union > 0 else 0.0
