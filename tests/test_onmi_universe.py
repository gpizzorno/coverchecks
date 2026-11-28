"""Tests for the one-universe convention of the stability measures.

`pairwise_agreements` hands Omega and the ONMI variants the same universe, the union of the covers' nodes. On covers
that drop nodes, as ego-splitting's size floor does, the universe changes the value.
"""

from __future__ import annotations

from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi
from coverchecks.metrics.stability import pairwise_agreements

SPAN_A = {0: ['a', 'b', 'c'], 1: ['d', 'e', 'f']}
SPAN_B = {0: ['a', 'b'], 1: ['c', 'd', 'e', 'f']}
# the union of the covers' nodes, and the same with two nodes neither cover places
UNION = ['a', 'b', 'c', 'd', 'e', 'f']
WIDER = [*UNION, 'x', 'y']


def test_an_explicit_spanning_universe_is_a_no_op() -> None:
    for variant in ('lfk', 'max'):
        assert overlapping_nmi(SPAN_A, SPAN_B, variant=variant) == \
            overlapping_nmi(SPAN_A, SPAN_B, variant=variant, nodes=UNION)


def test_a_wider_universe_changes_the_value() -> None:
    for variant in ('lfk', 'max'):
        assert overlapping_nmi(SPAN_A, SPAN_B, variant=variant, nodes=WIDER) != \
            overlapping_nmi(SPAN_A, SPAN_B, variant=variant)


def test_pairwise_agreements_hands_every_metric_the_same_universe() -> None:
    """On two covers that drop different nodes, ONMI reads their union, as Omega does.

    Cover c places {a, b, c, d} and cover d places {a, b, c, e}, so the shared universe is {a, ..., e}.
    """
    c = {0: ['a', 'b'], 1: ['c', 'd']}
    d = {0: ['a', 'b'], 1: ['c', 'e']}
    pairs = pairwise_agreements([c, d], 'onmi_max')
    [(_, _, value)] = pairs
    assert value == overlapping_nmi(c, d, variant='max', nodes=['a', 'b', 'c', 'd', 'e'])
