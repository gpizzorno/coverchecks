"""Tests for the undirected LFR generator used to replicate De Meo et al.

The generator has the properties of the 2008 construction (a planted partition of every node, degrees on the requested
power law with the requested mean, and the requested mixing), and it accepts beta = 1, which NetworkX refuses.
"""

from __future__ import annotations

import pytest

from coverchecks.benchmarks.lfr_undirected import _mean_power_law, generate_lfr_undirected, solve_min_degree


@pytest.mark.parametrize(('tau1', 'tau2'), [(2, 1), (2, 2), (3, 1), (3, 2)])
def test_de_meo_configurations_are_honoured(tau1: float, tau2: float) -> None:
    benchmark = generate_lfr_undirected(tau1=tau1, tau2=tau2, mu=0.3, average_degree=20,
                                        min_community=20, max_community=100, seed=5)
    graph = benchmark.graph.to_undirected(reciprocal=True)
    degrees = [d for _, d in graph.degree()]

    assert benchmark.describe()['realised_mu'] == pytest.approx(0.3, abs=0.03)
    assert sum(degrees) / len(degrees) == pytest.approx(20, rel=0.05)
    assert max(degrees) <= 50
    placed = sorted(node for members in benchmark.ground_truth.values() for node in members)
    assert placed == list(range(1000)), 'the reference must be a partition of every node'
    sizes = [len(m) for m in benchmark.ground_truth.values()]
    assert min(sizes) >= 20 and max(sizes) <= 100  # noqa: PT018


def test_it_is_stored_reciprocated_and_regenerates_exactly() -> None:
    first = generate_lfr_undirected(mu=0.4, seed=9)
    again = generate_lfr_undirected(mu=0.4, seed=9)

    assert sorted(first.graph.edges()) == sorted(again.graph.edges())
    assert first.describe()['reciprocity_pct'] == 100.0
    assert first.params['undirected'] is True
    undirected = first.graph.to_undirected(reciprocal=True)
    assert 2 * undirected.number_of_edges() == first.graph.number_of_edges()


def test_the_minimum_degree_gives_the_mean() -> None:
    for exponent in (2.0, 3.0):
        low = solve_min_degree(exponent, 20.0, 50)
        assert _mean_power_law(exponent, low, 50) == pytest.approx(20.0)
    with pytest.raises(ValueError, match='no minimum degree'):
        solve_min_degree(2.0, 60.0, 50)
