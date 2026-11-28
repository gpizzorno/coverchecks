"""Tests for the Omega index by binomial moments, which gives pair enumeration's two terms at any community size."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from coverchecks.metrics.omega_index import omega_index, omega_index_by_moments, omega_terms, omega_terms_by_moments

ROOT = Path(__file__).resolve().parents[1]


def _random_cover(rng: random.Random, nodes: list[int], outsiders: list[int]) -> dict[int, list[int]]:
    cover = {}
    for community in range(rng.randint(1, 8)):
        members = rng.sample(nodes + outsiders, rng.randint(1, len(nodes)))
        if rng.random() < 0.2:
            members += members[:2]  # a member listed twice counts once
        cover[community] = members
    return cover


@pytest.mark.parametrize('seed', range(20))
def test_both_terms_equal_pair_enumeration_to_the_last_bit(seed: int) -> None:
    """Integer arithmetic throughout, and the same two divisions, so the floats are identical, not close."""
    rng = random.Random(seed)
    for _ in range(25):
        nodes = list(range(rng.randint(2, 60)))
        # nodes outside a given universe are refused, so they appear only when the universe is the covers' own
        # union, which they then join
        universe = nodes if rng.random() < 0.7 else None
        outsiders = [] if universe is not None else [1000, 1001]
        a, b = _random_cover(rng, nodes, outsiders), _random_cover(rng, nodes, outsiders)
        assert omega_terms_by_moments(a, b, universe) == omega_terms(a, b, universe)


def test_a_cover_with_nodes_outside_the_given_universe_is_refused() -> None:
    """A cover read back from JSON holds string ids, which share no node with an integer universe."""
    as_read = {0: ['0', '1', '2'], 1: ['3', '4']}
    graph_nodes = [0, 1, 2, 3, 4]
    reference = {0: [0, 1, 2], 1: [3, 4]}
    for score in (omega_terms, omega_terms_by_moments, omega_index, omega_index_by_moments):
        with pytest.raises(ValueError, match='node ids as strings'):
            score(as_read, reference, graph_nodes)
    assert omega_index({0: [0, 1, 2], 1: [3, 4]}, reference, graph_nodes) == 1.0


def test_heavily_overlapping_covers_agree_too() -> None:
    """Five memberships a node, as on SLPA's covers, exercise the moments up to the fifth order."""
    rng = random.Random(99)
    nodes = list(range(30))
    for _ in range(20):
        a = {c: rng.sample(nodes, 18) for c in range(6)}
        b = {c: rng.sample(nodes, 15) for c in range(7)}
        assert omega_terms_by_moments(a, b, nodes) == omega_terms(a, b, nodes)


def test_identical_and_degenerate_covers() -> None:
    nodes = list(range(10))
    cover = {0: [0, 1, 2, 3], 1: [3, 4, 5], 2: [6, 7, 8, 9]}
    observed, expected = omega_terms_by_moments(cover, cover, nodes)
    assert observed == 1.0
    assert expected < 1.0
    assert omega_terms_by_moments({0: nodes}, {0: nodes}, nodes) == (1.0, 1.0)
    assert omega_terms_by_moments({0: [1]}, {0: [1]}, [1]) == (1.0, 1.0), 'fewer than two nodes'


def test_a_community_too_large_to_enumerate_is_scored() -> None:
    """The community of 50,000 nodes holds 1.25e9 pairs, where the moments need one count per subset."""
    nodes = list(range(60_000))
    giant = {0: nodes[:50_000], 1: nodes[50_000:]}
    split = {0: nodes[:25_000], 1: nodes[25_000:50_000], 2: nodes[50_000:]}
    observed, expected = omega_terms_by_moments(giant, split, nodes)
    together = 50_000 * 49_999 // 2 + 10_000 * 9_999 // 2
    apart_in_split = 25_000 * 25_000  # pairs the giant community joins and the split separates
    total = 60_000 * 59_999 // 2
    assert observed == (total - apart_in_split) / total
    assert 0 < expected < 1
    assert together > 1e9


@pytest.mark.skipif(not (ROOT / 'data' / 'enron').exists(), reason='the Enron graph is not downloaded here')
def test_the_recorded_exact_values_of_the_first_calibration_are_reproduced() -> None:
    """The moments give, bit for bit, the values enumeration recorded for twelve Enron OSLOM pairs.

    The values are read from `runs/sampled_omega_calibration.json`, so the slow enumeration is not repeated.
    """
    from coverchecks.datasets import load_dataset  # noqa: PLC0415
    from coverchecks.diagnostics import load_cover  # noqa: PLC0415

    options = {'enron_diagnostics_dwo_covers': {'internal_only': True, 'min_weight': 1},
               'enron_full_diagnostics_dwo_covers': {'internal_only': False, 'min_weight': 1}}
    calibration = json.loads((ROOT / 'runs' / 'sampled_omega_calibration.json').read_text())
    universes = {name: sorted(load_dataset('enron', ROOT / 'data', opts).nodes()) for name, opts in options.items()}
    for pair in calibration['pairs']:
        a, b = (load_cover(ROOT / 'runs' / pair['directory'] / name) for name in pair['pair'])
        observed, expected = omega_terms_by_moments(a, b, universes[pair['directory']])
        assert (observed - expected) / (1 - expected) == pair['exact'], pair['pair']


def test_the_index_by_moments_is_the_index() -> None:
    rng = random.Random(7)
    for _ in range(50):
        nodes = list(range(rng.randint(2, 40)))
        a, b = _random_cover(rng, nodes, []), _random_cover(rng, nodes, [])
        assert omega_index_by_moments(a, b, nodes) == omega_index(a, b, nodes)
    assert omega_index_by_moments({0: [1, 2]}, {0: [1, 2]}) == 1.0


# --- moments first, above the enumeration budget -----------------------------------------------------------------


def _three_covers() -> list[dict[int, list[int]]]:
    rng = random.Random(11)
    nodes = list(range(60))
    return [_random_cover(rng, nodes, []) for _ in range(3)]


def test_the_battery_computes_stability_exactly_above_the_budget() -> None:
    """With no budget at all the diagnostics take the moments path, and give the enumerated pairs bit for bit."""
    from coverchecks.diagnostics import stability_or_reason  # noqa: PLC0415

    covers = _three_covers()
    enumerated = stability_or_reason(covers, budget_gib=1e9)
    exact = stability_or_reason(covers, budget_gib=0.0)
    assert exact['omega_method'] == 'moments'
    assert 'stability_skipped' not in exact
    assert 'omega_sampled_mean' not in exact
    assert [p['omega'] for p in exact['agreement_pairs']] == [p['omega'] for p in enumerated['agreement_pairs']]
    assert exact['omega_mean'] == enumerated['omega_mean']


def test_the_battery_samples_only_where_the_moments_are_unaffordable(monkeypatch: pytest.MonkeyPatch) -> None:
    from coverchecks import diagnostics  # noqa: PLC0415

    monkeypatch.setattr(diagnostics, 'MOMENTS_COST_LIMIT', 0)
    record = diagnostics.stability_or_reason(_three_covers(), budget_gib=0.0, omega_samples=2_000)
    assert 'omega_sampled_mean' in record
    assert 'omega_method' not in record


def test_the_harness_scores_accuracy_exactly_above_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The accuracy against a reference cover is exact, and the row records how it was computed."""
    from coverchecks import scoring  # noqa: PLC0415

    detected, reference = _three_covers()[:2]
    nodes = list(range(60))
    monkeypatch.setattr(scoring, 'OMEGA_BUDGET_GIB', 0.0)
    scored = scoring._score_against_reference(detected, reference, nodes)  # noqa: SLF001
    assert scored['omega'] == omega_index(detected, reference, nodes)
    assert scored['omega_moments']
    assert not scored['omega_sampled']
    note = scoring.reference_sampling_note([scored])
    assert note['gt_omega_moments_seeds'] == 1
    assert 'gt_omega_sampled_seeds' not in note
    monkeypatch.setattr(scoring, 'MOMENTS_COST_LIMIT', 0)
    assert scoring._score_against_reference(detected, reference, nodes)['omega_sampled']  # noqa: SLF001


def test_the_harness_computes_stability_exactly_above_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from coverchecks import scoring  # noqa: PLC0415
    from coverchecks.metrics.covers import comms_dict_to_nodes  # noqa: PLC0415

    as_nodes = [comms_dict_to_nodes(c) for c in _three_covers()]
    enumerated = scoring._stability_summary(as_nodes, ('omega',))  # noqa: SLF001
    monkeypatch.setattr(scoring, 'OMEGA_BUDGET_GIB', 0.0)
    exact = scoring._stability_summary(as_nodes, ('omega',))  # noqa: SLF001
    assert exact['omega_method'] == 'moments'
    assert 'omega_sampled' not in exact
    assert exact['omega_mean'] == enumerated['omega_mean']
    assert exact['omega_min'] == enumerated['omega_min']


@pytest.mark.skipif(not (ROOT / 'runs' / 'omega_exact_large.json').exists(), reason='the exact large cells are not scored')
def test_the_exact_large_cells_agree_with_the_estimates_they_replace() -> None:
    """The estimator is unbiased to about 0.001, so an exact value far from its estimate is a scoring error.

    Covers whose node ids are read as strings, for example, score zero everywhere.
    """
    cells = json.loads((ROOT / 'runs' / 'omega_exact_large.json').read_text())['cells']
    assert len(cells) == 27
    assert all(abs(c['gt_omega_mean'] - c['recorded_mean']) < 0.005 for c in cells)


def test_the_sweep_loader_restores_the_graphs_own_node_ids(tmp_path: Path) -> None:
    """A sweep cover is written node -> communities, so its ids come back as strings, and the loader restores them."""
    from coverchecks.diagnostics import load_sweep_covers  # noqa: PLC0415

    path = tmp_path / 'cover.json'
    path.write_text(json.dumps([{0: [7], 1: [7, 8], 2: [8]}, {0: [7], 1: [7], 2: [8]}]))  # json.dumps makes the keys strings
    covers = load_sweep_covers(path, [0, 1, 2])
    assert covers == [{7: [0, 1], 8: [1, 2]}, {7: [0, 1], 8: [2]}]
    assert omega_index(covers[0], {7: [0, 1], 8: [1, 2]}, [0, 1, 2]) == 1.0
    named = load_sweep_covers(path, ['0', '1', '2'])  # a graph labelled by strings is restored alike
    assert named[0] == {7: ['0', '1'], 8: ['1', '2']}
    with pytest.raises(ValueError, match='is not one of the graph'):
        load_sweep_covers(path, [0, 1])
