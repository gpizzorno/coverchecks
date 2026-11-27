"""Implementation of the overlapping NMI (Lancichinetti, Fortunato, and Kertesz, 2009) and NMI_max (McDaid et al., 2011)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from coverchecks.metrics.covers import Cover, _given_universe


def _binary_entropy(probability: float) -> float:
    """Return the entropy contribution -p*log2(p), with the p=0 limit taken as 0."""
    return -probability * math.log2(probability) if probability > 0 else 0.0


def _conditional_entropy_pair(x_set: set[Any], y_set: set[Any], n_nodes: int) -> float | None:
    """Return H(X_k | Y_l) for two communities treated as binary random variables.

    Returns None when the LFK constraint h(p11) + h(p00) > h(p01) + h(p10) fails, so that the
    pair is never taken as a best match.
    """
    n11 = len(x_set & y_set)
    n10 = len(x_set) - n11
    n01 = len(y_set) - n11
    n00 = n_nodes - n11 - n10 - n01

    p11, p10, p01, p00 = n11 / n_nodes, n10 / n_nodes, n01 / n_nodes, n00 / n_nodes

    if _binary_entropy(p11) + _binary_entropy(p00) <= _binary_entropy(p01) + _binary_entropy(p10):
        return None

    joint = _binary_entropy(p11) + _binary_entropy(p10) + _binary_entropy(p01) + _binary_entropy(p00)
    marginal_y = _binary_entropy(p11 + p01) + _binary_entropy(p10 + p00)
    return joint - marginal_y


def _conditional_entropies(
    cover_x: Cover,
    cover_y: Cover,
    n_nodes: int,
) -> list[tuple[float, float]]:
    """Return [(H(X_k | Y), H(X_k))] for every community in cover_x.

    H(X_k | Y) is the minimum over the communities of Y that satisfy the LFK constraint, or
    H(X_k) when none does.
    """
    y_sets = [set(members) for members in cover_y.values()]
    entropies = []

    for x_members in cover_x.values():
        x_set = set(x_members)
        fraction = len(x_set) / n_nodes
        h_x = _binary_entropy(fraction) + _binary_entropy(1.0 - fraction)

        best: float | None = None
        for y_set in y_sets:
            conditional = _conditional_entropy_pair(x_set, y_set, n_nodes)
            if conditional is not None and (best is None or conditional < best):
                best = conditional

        entropies.append((h_x if best is None else best, h_x))

    return entropies


def overlapping_nmi(
    cover_a: Cover,
    cover_b: Cover,
    variant: str = 'lfk',
    nodes: list[Any] | None = None,
) -> float:
    """Calculate the normalized mutual information between two overlapping covers.

    Each community is treated as a binary random variable over the node set, so a node may
    belong to any number of communities. Under 'lfk', a community spanning every node, or none,
    has zero entropy and is left out of the average.

    Arguments:
        cover_a: Dict mapping community ID -> list of node IDs
        cover_b: Dict mapping community ID -> list of node IDs
        variant: 'lfk' for Lancichinetti, Fortunato, and Kertesz (2009), or 'max' for the
            NMI_max of McDaid et al. (2011)
        nodes: Node universe, by default the union of both covers' nodes

    Returns:
        NMI in [0, 1], 1.0 for identical covers.

    """
    if variant not in {'lfk', 'max'}:
        msg = f"variant must be 'lfk' or 'max', got {variant!r}"
        raise ValueError(msg)

    node_list = _given_universe(nodes, cover_a, cover_b)
    n_nodes = len(node_list)
    if n_nodes == 0 or not cover_a or not cover_b:
        return 0.0

    x_given_y = _conditional_entropies(cover_a, cover_b, n_nodes)
    y_given_x = _conditional_entropies(cover_b, cover_a, n_nodes)

    if variant == 'lfk':
        # H(X|Y)_norm = mean_k H(X_k|Y) / H(X_k), over the communities with H(X_k) > 0
        def normalized_mean(entropies: list[tuple[float, float]]) -> float:
            terms = [conditional / marginal for conditional, marginal in entropies if marginal > 0]
            return float(np.mean(terms)) if terms else 0.0

        lfk = 1.0 - 0.5 * (normalized_mean(x_given_y) + normalized_mean(y_given_x))
        return min(1.0, max(0.0, lfk))

    # 'max' divides the summed mutual information by the larger cover entropy
    h_x = sum(marginal for _, marginal in x_given_y)
    h_y = sum(marginal for _, marginal in y_given_x)
    h_x_given_y = sum(conditional for conditional, _ in x_given_y)
    h_y_given_x = sum(conditional for conditional, _ in y_given_x)

    denominator = max(h_x, h_y)
    if denominator <= 0:
        return 0.0

    mutual_information = 0.5 * ((h_x - h_x_given_y) + (h_y - h_y_given_x))
    return max(0.0, mutual_information / denominator)
