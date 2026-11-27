"""Implementation of the adjusted Rand index between covers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score


def ari_ov(communities_list: list[dict[str, list[int]]]) -> tuple[float, float]:
    """Calculate the ARI between covers, each collapsed to one membership per node.

    .. warning::
       Each node keeps only its first community (``comms[0]``), so every further membership is
       discarded. :func:`omega_index` and :func:`overlapping_nmi` score the overlap.

    Arguments:
        communities_list: List of dicts mapping node -> list of community IDs

    Returns:
        Tuple of (min ARI, mean ARI) across all pairs of community assignments

    Raises:
        ValueError: if the runs do not all place the same nodes, each in at least one community.

    """
    if len(communities_list) < 2:  # noqa: PLR2004
        return 1.0, 1.0

    # the runs' labels are aligned by sorted node, so every run must place the same nodes
    placed = [frozenset(node for node, comms in communities.items() if comms) for communities in communities_list]
    if any(
        nodes != placed[0] or len(nodes) != len(communities)
        for nodes, communities in zip(placed, communities_list, strict=True)
    ):
        msg = 'ari_ov needs every run to place the same nodes, each in at least one community'
        raise ValueError(msg)

    # each node keeps its first community
    hard_partitions = []
    for communities in communities_list:
        partition = {}
        for node, comms in communities.items():
            partition[node] = comms[0] if comms else 0
        hard_partitions.append([partition.get(node, 0) for node in sorted(partition.keys())])

    ari_vals = []
    for i in range(len(hard_partitions)):
        for j in range(i + 1, len(hard_partitions)):
            ari_vals.append(adjusted_rand_score(hard_partitions[i], hard_partitions[j]))

    ari_mean = np.mean(ari_vals) if ari_vals else 1.0
    ari_min = np.min(ari_vals) if ari_vals else 1.0

    return ari_min, ari_mean
