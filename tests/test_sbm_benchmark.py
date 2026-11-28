"""Tests for the generator of the block-model suite, the second planted family."""

from __future__ import annotations

from pathlib import Path

import pytest

from coverchecks.benchmarks import generate_sbm, load_sbm


@pytest.mark.parametrize('mu', [0.1, 0.3, 0.5, 0.8])
def test_realised_mixing_tracks_the_request(mu: float) -> None:
    """Mixing is a rate applied to a random draw, not a budget, so the realized value is within 0.06 of the request."""
    described = generate_sbm(n_nodes=600, mu=mu, seed=7).describe()

    assert described['realised_mu'] == pytest.approx(mu, abs=0.06)


def test_community_sizes_stay_inside_the_drawn_range() -> None:
    """Community sizes are drawn uniformly from the range, unlike LFR's power law, and spread across it.

    Dealing nodes round-robin would ignore the size draw and give communities of nearly equal size.
    """
    described = generate_sbm(n_nodes=1000, min_community=30, max_community=100, seed=11).describe()

    assert described['min_community_size'] >= 30
    assert described['max_community_size'] <= 100
    # spread across the range, not clustered at the mean
    assert described['max_community_size'] - described['min_community_size'] > 20


def test_planted_overlap_is_what_was_asked_for() -> None:
    described = generate_sbm(n_nodes=1000, on=300, om=2, seed=11).describe()

    assert described['overlap_pct'] == pytest.approx(30.0)
    assert described['mean_memberships'] == pytest.approx(1.3, abs=0.01)
    assert described['max_memberships'] == 2


def test_a_partition_is_planted_when_no_overlap_is_asked_for() -> None:
    described = generate_sbm(n_nodes=600, on=0, seed=3).describe()

    assert described['overlap_pct'] == 0.0
    assert described['mean_memberships'] == pytest.approx(1.0)
    assert described['unassigned_nodes'] == 0


def test_the_graph_is_directed_and_every_node_is_covered() -> None:
    benchmark = generate_sbm(n_nodes=500, seed=5)
    covered = {node for members in benchmark.ground_truth.values() for node in members}

    assert benchmark.graph.is_directed()
    assert covered == set(range(500))


def test_a_fixed_seed_reproduces_the_graph_and_the_cover() -> None:
    first, second = generate_sbm(n_nodes=400, seed=99), generate_sbm(n_nodes=400, seed=99)

    assert set(first.graph.edges()) == set(second.graph.edges())
    assert first.ground_truth == second.ground_truth


def test_a_different_seed_gives_a_different_graph() -> None:
    first, second = generate_sbm(n_nodes=400, seed=1), generate_sbm(n_nodes=400, seed=2)

    assert set(first.graph.edges()) != set(second.graph.edges())


def test_mixing_rises_with_mu() -> None:
    realised = [generate_sbm(n_nodes=500, mu=mu, seed=4).describe()['realised_mu']
                for mu in (0.1, 0.3, 0.5, 0.7)]

    assert realised == sorted(realised)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    benchmark = generate_sbm(n_nodes=300, on=60, seed=13)
    reloaded = load_sbm(benchmark.save(tmp_path / 'b.json.gz'))

    assert set(reloaded.graph.edges()) == set(benchmark.graph.edges())
    assert reloaded.ground_truth == {int(k): v for k, v in benchmark.ground_truth.items()}
    assert reloaded.graph.number_of_nodes() == benchmark.graph.number_of_nodes()


@pytest.mark.parametrize('mu', [-0.1, 1.0, 1.5])
def test_an_out_of_range_mixing_is_refused(mu: float) -> None:
    with pytest.raises(ValueError, match='mu must be in'):
        generate_sbm(n_nodes=200, mu=mu)
