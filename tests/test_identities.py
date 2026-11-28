"""The ring and damping identities of the criteria paper's validation of the quality measures, at every point.

The ring identity is checked on freshly built rings for four clique sizes, and the damping identity at every rung of
every deposited ladder.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'resolution_limit', Path(__file__).parent.parent / 'scripts' / 'resolution_limit.py')
assert _SPEC is not None
assert _SPEC.loader is not None
ring = importlib.util.module_from_spec(_SPEC)
sys.modules['resolution_limit'] = ring
_SPEC.loader.exec_module(ring)


@pytest.mark.parametrize(('clique_size', 'crossover'), [(3, 8), (4, 14), (5, 22), (6, 32)])
def test_the_ring_crossover_is_q_q_minus_one_plus_two(clique_size: int, crossover: int) -> None:
    assert clique_size * (clique_size - 1) + 2 == crossover


@pytest.mark.parametrize('clique_size', [3, 4, 5, 6])
def test_the_ring_margin_is_exactly_one_over_k_minus_one_over_r(clique_size: int) -> None:
    """Merged-pair minus planted score, for Q_d and Q_dwo, is 1/K - 1/r with K = q(q-1)+2."""
    crossover = clique_size * (clique_size - 1) + 2
    for cliques in (crossover - 2, crossover, crossover + 2, 2 * crossover):
        result = ring.evaluate(cliques, clique_size)
        for measure in ('DQ', 'Q_dwo'):
            margin = result['merged'][measure] - result['truth'][measure]
            assert margin == pytest.approx(1 / crossover - 1 / cliques, abs=1e-12), (clique_size, cliques, measure)


def test_the_damping_identity_holds_at_every_deposited_rung() -> None:
    """On a partition Q_ov - Q_d is exactly Newman's null term minus the damped one."""
    payload = sources.run('damping.json')
    rungs = 0
    for graph in payload['graphs']:
        for rung in graph['rungs']:
            gap = (rung['Q_ov'] - rung['Q_d']) - (rung['newman_null'] - rung['damped_null'])
            assert abs(gap) < payload['identity_tolerance'], (graph['stem'], rung['k'], gap)
            assert rung['Q_ov'] == pytest.approx(rung['internal_fraction'] - rung['damped_null'], abs=1e-9)
            rungs += 1
    assert rungs > 9 * 10, 'every rung of every partition graph, not a sample'
