"""Tests for the validation ladders of `scripts/validate_quality_measures.py` and `coverchecks.validation`.

The ladders conserve the node set, not the membership count. The count is conserved only where the reference cover is
a partition, since fusing two communities that share a node loses one membership to the union, and the noise ladder
loses one whenever a reassignment lands on a community the node already holds.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx
import pytest

_SPEC = importlib.util.spec_from_file_location(
    'validate_quality_measures',
    Path(__file__).parent.parent / 'scripts' / 'validate_quality_measures.py')
assert _SPEC is not None
assert _SPEC.loader is not None
qv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qv)

assert_conserved = qv._assert_conserved  # noqa: SLF001

# a partition of 12 nodes into three communities of four
PARTITION = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [8, 9, 10, 11]}

# the same nodes, with nodes 3 and 4 each holding two memberships
OVERLAPPING = {0: [0, 1, 2, 3, 4], 1: [3, 4, 5, 6, 7], 2: [8, 9, 10, 11]}


def _defective_merge_ladder(truth: dict, steps: int) -> list[dict]:
    """Build a merge ladder that deletes communities instead of fusing them.

    Identical to `merge_ladder` except that the fused members are looked up in `truth` rather
    than in `current`. After the first rung the keys have been re-indexed, so the lookup fetches
    an unrelated community, or nothing.
    """
    ladder: list[dict] = []
    current = {cid: list(members) for cid, members in truth.items()}
    for _ in range(steps):
        if len(current) < 2:
            break
        order = sorted(current, key=lambda c: len(current[c]))
        a, b = order[0], order[1]
        fused = sorted(set(truth.get(a, [])) | set(truth.get(b, [])))
        remaining = [list(m) for cid, m in current.items() if cid not in (a, b)]
        current = dict(enumerate([*remaining, fused]))
        ladder.append({i: list(m) for i, m in current.items()})
    return ladder


def test_the_assertion_catches_the_defect_the_paper_says_it_would_have():
    """The conservation check catches a merge ladder that deletes communities (criteria paper, Section 4.1)."""
    ladder = _defective_merge_ladder(PARTITION, steps=2)
    with pytest.raises(ValueError, match='dropped'):
        assert_conserved('ring', 'merge', ladder, PARTITION)


def test_the_correct_merge_ladder_passes_to_the_floor():
    """The merge ladder run to k = 1 conserves the node set at every rung."""
    assert_conserved('ring', 'merge', qv.merge_ladder(PARTITION, len(PARTITION) - 1), PARTITION)


def test_membership_loss_is_refused_on_a_partition():
    """Where the reference cover is a partition, a lost membership is a lost node, and is refused."""
    dropped = [{0: [0, 1, 2, 3], 1: [4, 5, 6, 7], 2: [8, 9, 10]}]
    with pytest.raises(ValueError, match='dropped'):
        assert_conserved('ring', 'merge', dropped, PARTITION)


def test_membership_loss_is_allowed_on_an_overlapping_cover():
    """Fusing two communities that share a node loses a membership, and the ladder is still accepted."""
    ladder = qv.merge_ladder(OVERLAPPING, len(OVERLAPPING) - 1)
    fused_shared = [rung for rung in ladder
                    if sum(len(m) for m in rung.values())
                    < sum(len(m) for m in OVERLAPPING.values())]
    assert fused_shared, 'expected at least one rung to lose a membership to the union'
    assert_conserved('ring', 'merge', ladder, OVERLAPPING)


def test_every_ladder_conserves_the_node_set_on_an_overlapping_cover():
    nodes = sorted({n for members in OVERLAPPING.values() for n in members})
    assert_conserved('ring', 'merge', qv.merge_ladder(OVERLAPPING, len(OVERLAPPING) - 1),
                     OVERLAPPING)
    assert_conserved('ring', 'split', qv.split_ladder(OVERLAPPING, 4, seed=42), OVERLAPPING)
    assert_conserved(
        'ring', 'noise',
        [qv.noise_ladder(OVERLAPPING, nodes, lvl, seed=42) for lvl in qv.NOISE_LEVELS],
        OVERLAPPING)


def test_the_ladder_floor_is_the_single_community_cover():
    """Run to k = 1, the last rung is the one-community cover that `evaluate` scores separately."""
    ladder = qv.merge_ladder(PARTITION, len(PARTITION) - 1)
    assert len(ladder[-1]) == 1
    nodes = {n for members in PARTITION.values() for n in members}
    assert set(next(iter(ladder[-1].values()))) == nodes


def test_the_random_rule_visits_a_different_path_but_the_same_endpoints():
    """The random rule changes which covers are visited, not their community counts or their node set."""
    smallest = qv.merge_ladder(PARTITION, len(PARTITION) - 1)
    random_rule = qv.merge_ladder(PARTITION, len(PARTITION) - 1, rule='random', seed=1)
    assert len(smallest) == len(random_rule)
    assert [len(c) for c in smallest] == [len(c) for c in random_rule]
    assert_conserved('ring', 'merge', random_rule, PARTITION)


def test_evaluate_records_the_ladder_floor_and_refuses_an_undirected_graph():
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 0), (2, 3), (3, 2), (1, 2), (2, 1)])
    truth = {0: [0, 1], 1: [2, 3]}
    record = qv.evaluate('tiny', graph, truth)
    assert record['ladders']['merge_floor'] == 1
    assert record['ladders']['merge_rule'] == 'smallest'
    assert qv.evaluate('tiny', nx.Graph(graph), truth) is None


# ---------------------------------------------------------------------------
# the structural split ladder
# ---------------------------------------------------------------------------


def _two_cliques() -> nx.DiGraph:
    """Return two directed 6-cliques joined by one reciprocal edge, to be labelled as one community."""
    graph = nx.DiGraph()
    for block in (range(6), range(6, 12)):
        graph.add_edges_from((i, j) for i in block for j in block if i != j)
    graph.add_edges_from([(5, 6), (6, 5)])
    return graph


def test_the_structural_split_cuts_along_the_planted_boundary() -> None:
    graph = _two_cliques()
    ladder = qv.split_ladder({0: list(range(12))}, 1, seed=42, rule='structural', graph=graph)

    halves = sorted(sorted(members) for members in ladder[0].values())
    assert halves == [list(range(6)), list(range(6, 12))]


def test_a_disconnected_community_splits_along_its_components() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 3)])
    ladder = qv.split_ladder({0: [0, 1, 2, 3, 4]}, 1, seed=1, rule='structural', graph=graph)

    assert sorted(sorted(m) for m in ladder[0].values()) == [[0, 1, 2], [3, 4]]


def test_the_structural_ladder_conserves_every_node() -> None:
    graph = _two_cliques()
    truth = {0: list(range(12))}
    ladder = qv.split_ladder(truth, 4, seed=3, rule='structural', graph=graph)

    qv._assert_conserved('toy', 'split_structural', ladder, truth)  # noqa: SLF001
    assert [len(c) for c in ladder] == [2, 3, 4, 5]


def test_the_split_rules_are_checked() -> None:
    with pytest.raises(ValueError, match='needs the graph'):
        qv.split_ladder({0: [0, 1]}, 1, seed=0, rule='structural')
    with pytest.raises(ValueError, match="'random' or 'structural'"):
        qv.split_ladder({0: [0, 1]}, 1, seed=0, rule='spectral')


def test_the_random_ladder_is_unchanged() -> None:
    """The default split ladder is the random one."""
    truth = {0: list(range(10)), 1: list(range(10, 20))}
    assert qv.split_ladder(truth, 3, seed=42) == qv.split_ladder(truth, 3, seed=42, rule='random')


# --- the public entry point --------------------------------------------------------------------
# `validate_measure` runs the protocol of the criteria paper's Section 4.1 as one call, with the ladders above

from coverchecks import validation  # noqa: E402


def _planted(size: int = 6) -> tuple[nx.DiGraph, dict[int, list[int]]]:
    """Return three directed cliques of `size` nodes joined by single bridges, with their planted partition."""
    graph = nx.DiGraph()
    cover = {index: list(range(index * size, (index + 1) * size)) for index in range(3)}
    for members in cover.values():
        graph.add_edges_from((a, b) for a in members for b in members if a != b)
    graph.add_edges_from([(0, size), (size, 2 * size), (2 * size, 0)])
    return graph, cover


def _pair_agreement(reference: dict[int, list[int]]):
    """Return a measure that is maximal exactly at covers pair-equivalent to `reference`.

    Community ids carry no meaning across covers, so the score is the negated size of the symmetric difference
    between the two covers' sets of co-membered node pairs.
    """
    def pairs(cover: dict) -> frozenset:
        return frozenset(frozenset((a, b)) for members in cover.values()
                         for a in members for b in members if a != b)
    truth = pairs(reference)
    return lambda _graph, cover: -len(pairs(cover) ^ truth)


def test_a_faithful_measure_passes() -> None:
    graph, truth = _planted()
    verdict = validation.validate_measure(_pair_agreement(truth), graph, truth)

    assert verdict.reference == 0
    assert verdict.passes
    assert verdict.failures() == ()
    assert verdict.beats_degenerate
    assert {ladder.ladder for ladder in verdict.ladders} == {'merge', 'split', 'split_structural', 'noise'}


def test_one_draw_per_level_fails_a_faithful_measure() -> None:
    """With one draw per noise level, a measure maximal exactly at the planted cover still fails the noise ladder.

    Drawn once per level, it rises from -63 at level 0.8 to -60 at level 1.0, since both covers are nearly random
    and the single draw decides their order.
    """
    graph, truth = _planted()
    verdict = validation.validate_measure(_pair_agreement(truth), graph, truth, noise_draws_per_level=1)
    [noise] = [ladder for ladder in verdict.ladders if ladder.ladder == 'noise']
    assert noise.peaks_at_reference
    assert noise.first_rise_at == 'p=1.0'
    assert verdict.failures() == ('noise',)


def test_a_coarse_biased_measure_fails_the_merge_ladder_and_the_degenerate_covers() -> None:
    """A maximum on the merge ladder marks a bias towards coarse covers (criteria paper, Section 4.1)."""
    graph, truth = _planted()
    verdict = validation.validate_measure(lambda _g, cover: -len(cover), graph, truth)

    assert not verdict.passes
    assert verdict.failures() == ('merge', 'degenerate')
    [merge] = [ladder for ladder in verdict.ladders if ladder.ladder == 'merge']
    assert merge.best_rival_at == 'k=1'
    assert merge.best_rival == -1
    assert verdict.one_community == -1


def test_the_noise_ladder_fails_on_a_rise_below_the_reference() -> None:
    """Under noise the mean never rises, which is more than peaking at the reference (criteria paper, Section 4.1)."""
    reading = validation._read_noise(1.0, [('p=0.1', 0.5, 0.0), ('p=0.2', 0.7, 0.0), ('p=0.4', 0.6, 0.0)])  # noqa: SLF001
    assert reading.peaks_at_reference
    assert not reading.passes
    assert reading.first_rise_at == 'p=0.2'
    level = validation._read_noise(1.0, [('p=0.1', 0.5, 0.0), ('p=0.2', 0.5, 0.0), ('p=0.4', 0.2, 0.0)])  # noqa: SLF001
    assert level.passes, 'a tie between two levels is not a rise'
    assert level.first_rise_at is None


def test_a_rise_counts_only_when_the_draws_resolve_it() -> None:
    """A rise must exceed two standard errors of the difference of the two means, 0.141 for errors of 0.05 each."""
    unresolved = [('p=0.8', 0.50, 0.05), ('p=1.0', 0.60, 0.05)]
    resolved = [('p=0.8', 0.50, 0.05), ('p=1.0', 0.70, 0.05)]
    assert validation.first_resolved_rise(1.0, unresolved) is None
    assert validation.first_resolved_rise(1.0, resolved) == 'p=1.0'
    assert validation.first_resolved_rise(1.0, unresolved, resolution=1.0) == 'p=1.0'
    assert validation.first_resolved_rise(0.4, [('p=0.1', 0.5, 0.2)]) is None, 'the reference has no error of its own'
    assert validation.mean_and_error([1.0]) == (1.0, 0.0)
    mean, error = validation.mean_and_error([1.0, 2.0, 3.0])
    assert (mean, error) == pytest.approx((2.0, 1 / 3 ** 0.5))


def test_the_draws_are_seeded_from_the_deposited_ladder() -> None:
    """The first draw at the default seed is the ladder of the single-draw results."""
    graph, truth = _planted()
    nodes = sorted(graph, key=repr)
    drawn = list(validation.noise_draws(truth, nodes, validation.NOISE_LEVELS, draws=3))
    assert [(level, draw) for level, draw, _ in drawn][:4] == [(0.1, 0), (0.1, 1), (0.1, 2), (0.2, 0)]
    assert len(drawn) == 3 * 6, 'level zero is the reference and is not drawn'
    assert drawn[0][2] == validation.noise_ladder(truth, nodes, 0.1, seed=42)
    assert drawn[1][2] == validation.noise_ladder(truth, nodes, 0.1, seed=43)
    with pytest.raises(ValueError, match='at least one'):
        list(validation.noise_draws(truth, nodes, (0.1,), draws=0))


def test_a_measure_that_rewards_randomness_fails_the_noise_ladder_alone() -> None:
    """A score that climbs back towards the reference as memberships are randomized, without ever reaching it."""
    graph, truth = _planted()
    distance = _pair_agreement(truth)

    def measure(_graph: nx.Graph, cover: dict) -> float:
        away = -distance(_graph, cover)
        return 0.0 if away == 0 else -1.0 / (1 + away)

    verdict = validation.validate_measure(measure, graph, truth)
    [noise] = [ladder for ladder in verdict.ladders if ladder.ladder == 'noise']
    assert noise.peaks_at_reference, 'no level outscores the reference'
    assert noise.first_rise_at is not None
    assert verdict.failures() == ('noise',)


def test_a_malformed_reference_is_refused() -> None:
    graph, truth = _planted()
    with pytest.raises(ValueError, match='at least two communities'):
        validation.validate_measure(lambda _g, _c: 0.0, graph, {0: sorted(graph)})
    with pytest.raises(ValueError, match='empty community'):
        validation.validate_measure(lambda _g, _c: 0.0, graph, {**truth, 3: []})
    with pytest.raises(ValueError, match='does not contain'):
        validation.validate_measure(lambda _g, _c: 0.0, graph, {**truth, 3: [99]})
    with pytest.raises(ValueError, match='split_steps'):
        validation.validate_measure(lambda _g, _c: 0.0, graph, truth, split_steps=0)
    with pytest.raises(ValueError, match='above zero'):
        validation.validate_measure(lambda _g, _c: 0.0, graph, truth, noise_levels=(0.0,))


def test_a_measure_that_is_not_a_function_of_its_cover_is_refused() -> None:
    """A score the cover does not determine is refused by the floor cross-check.

    The merge floor and the one-community cover are the same cover, so a measure that scores them differently is not
    a function of the cover.
    """
    graph, truth = _planted()
    counter = iter(range(1000))
    with pytest.raises(ValueError, match='not a function of the cover alone'):
        validation.validate_measure(lambda _g, _c: float(next(counter)), graph, truth)


def test_the_verdict_is_deterministic() -> None:
    graph, truth = _planted()
    measure = _pair_agreement(truth)
    assert (validation.validate_measure(measure, graph, truth)
            == validation.validate_measure(measure, graph, truth))


def test_the_script_and_the_package_share_one_implementation() -> None:
    """The script imports the package's ladders rather than copying them."""
    assert qv.merge_ladder is validation.merge_ladder
    assert qv.split_ladder is validation.split_ladder
    assert qv.noise_ladder is validation.noise_ladder
    assert qv._assert_conserved is validation.assert_conserved  # noqa: SLF001
