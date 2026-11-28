"""Tests for Danon et al.'s NMI as De Meo et al. use it (`danon_nmi`)."""

from __future__ import annotations

import random

import pytest
from sklearn.metrics import normalized_mutual_info_score

from coverchecks.metrics.normalized_mutual_information import danon_nmi


def _labels_to_cover(labels: list[int]) -> dict[int, list[int]]:
    cover: dict[int, list[int]] = {}
    for node, label in enumerate(labels):
        cover.setdefault(label, []).append(node)
    return cover


def test_on_partitions_it_is_the_arithmetic_normalised_mi() -> None:
    rng = random.Random(3)
    for _ in range(20):
        a = [rng.randrange(5) for _ in range(200)]
        b = [rng.randrange(7) for _ in range(200)]
        expected = normalized_mutual_info_score(a, b, average_method='arithmetic')
        assert danon_nmi(_labels_to_cover(a), _labels_to_cover(b)) == pytest.approx(expected)


def test_identity_one_and_single_community_zero() -> None:
    cover = {0: [0, 1, 2], 1: [3, 4], 2: [5]}
    assert danon_nmi(cover, cover) == pytest.approx(1.0)
    assert danon_nmi(cover, {0: list(range(6))}) == pytest.approx(0.0)
    assert danon_nmi({0: [0, 1]}, {0: [0, 1]}) == 0.0


def test_an_unassigned_node_drops_out_of_the_matrix() -> None:
    """As defined, a node in no detected community is absent from every column."""
    reference = {0: [0, 1, 2], 1: [3, 4, 5]}
    detected = {0: [0, 1, 2], 1: [3, 4]}
    assert danon_nmi(reference, detected) == pytest.approx(1.0)
    assert danon_nmi(reference, {**detected, 2: [5]}) < 1.0
