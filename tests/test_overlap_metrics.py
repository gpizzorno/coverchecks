"""Tests for the overlap-aware accuracy indices, the stability measure, and Q_ov.

Expected values are computed by hand or checked against a reference implementation, not recorded from an earlier run.
"""

import math
import random
import tracemalloc

import networkx as nx
import pytest

from coverchecks.methods.slpa import slpa
from coverchecks.metrics.adjusted_rand_index import ari_ov
from coverchecks.metrics.average_best_match_f1 import average_f1
from coverchecks.metrics.covers import comms_dict_to_nodes
from coverchecks.metrics.omega_index import omega_index, omega_index_sampled
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi
from coverchecks.metrics.stability import pairwise_stability

# two disjoint blocks of four, a partition
TWO_BLOCKS = {0: [1, 2, 3, 4], 1: [5, 6, 7, 8]}


# ---------------------------------------------------------------------------
# Omega Index
# ---------------------------------------------------------------------------


def test_omega_identical_covers_is_one() -> None:
    assert omega_index(TWO_BLOCKS, TWO_BLOCKS) == pytest.approx(1.0)


def test_omega_identical_overlapping_covers_is_one() -> None:
    cover = {0: [1, 2, 3], 1: [3, 4, 5], 2: [1, 5]}  # nodes 1, 3, and 5 are shared
    assert omega_index(cover, cover) == pytest.approx(1.0)


def test_omega_hand_computed_value() -> None:
    """Worked example over four nodes, so every term can be checked by hand.

    A = {{1,2,3}}, B = {{1,2},{3,4}}. Pairs: 12 13 14 23 24 34.
      shared-community counts in A: 12->1 13->1 14->0 23->1 24->0 34->0
      shared-community counts in B: 12->1 13->0 14->0 23->0 24->0 34->1
    Agreements: 12 (1==1), 14 (0==0), 24 (0==0)  ->  Obs = 3/6 = 0.5
    Distribution over j: A has 3 pairs at j=1 and 3 at j=0, and B has 2 at j=1 and 4 at j=0.
      Exp = (3*4 + 3*2) / 36 = 18/36 = 0.5
    Omega = (0.5 - 0.5) / (1 - 0.5) = 0.0
    """
    cover_a = {0: [1, 2, 3]}
    cover_b = {0: [1, 2], 1: [3, 4]}
    assert omega_index(cover_a, cover_b, nodes=[1, 2, 3, 4]) == pytest.approx(0.0)


def test_omega_is_negative_when_worse_than_chance() -> None:
    cover_a = {0: [1, 2, 3, 4], 1: [5, 6, 7, 8]}
    cover_b = {0: [1, 5], 1: [2, 6], 2: [3, 7], 3: [4, 8]}
    assert omega_index(cover_a, cover_b) < 0.0


def test_omega_counts_membership_depth_not_just_co_membership() -> None:
    """Two covers agree on every pairing but differ in how many communities a pair shares."""
    single = {0: [1, 2, 3, 4]}
    doubled = {0: [1, 2, 3, 4], 1: [1, 2, 3, 4]}  # same pairs, but each shared twice
    assert omega_index(single, doubled) < 1.0


def test_omega_respects_an_explicit_node_universe() -> None:
    """Isolated nodes absent from both covers still contribute agreeing j=0 pairs."""
    cover_a = {0: [1, 2]}
    cover_b = {0: [1, 2]}
    narrow = omega_index(cover_a, cover_b)
    wide = omega_index(cover_a, cover_b, nodes=[1, 2, 3, 4, 5, 6])
    assert narrow == pytest.approx(1.0)
    assert wide == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# overlapping NMI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('variant', ['lfk', 'max'])
def test_onmi_identical_covers_is_one(variant: str) -> None:
    assert overlapping_nmi(TWO_BLOCKS, TWO_BLOCKS, variant) == pytest.approx(1.0)


@pytest.mark.parametrize('variant', ['lfk', 'max'])
def test_onmi_unrelated_covers_is_zero(variant: str) -> None:
    scrambled = {0: [1, 5], 1: [2, 6], 2: [3, 7], 3: [4, 8]}
    assert overlapping_nmi(TWO_BLOCKS, scrambled, variant) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('variant', ['lfk', 'max'])
def test_onmi_partial_agreement_is_between(variant: str) -> None:
    partial = {0: [1, 2, 3, 5], 1: [4, 6, 7, 8]}  # one node swapped between blocks
    score = overlapping_nmi(TWO_BLOCKS, partial, variant)
    assert 0.0 < score < 1.0


@pytest.mark.parametrize('variant', ['lfk', 'max'])
def test_onmi_stays_in_unit_interval(variant: str) -> None:
    cover_a = {0: [1, 2, 3], 1: [3, 4, 5], 2: [5, 6, 7]}
    cover_b = {0: [1, 4, 7], 1: [2, 3], 2: [5, 6, 1]}
    assert 0.0 <= overlapping_nmi(cover_a, cover_b, variant) <= 1.0


def test_onmi_rejects_unknown_variant() -> None:
    with pytest.raises(ValueError, match="variant must be 'lfk' or 'max'"):
        overlapping_nmi(TWO_BLOCKS, TWO_BLOCKS, 'nonsense')


def test_onmi_empty_cover_is_zero() -> None:
    assert overlapping_nmi(TWO_BLOCKS, {}) == 0.0


# ---------------------------------------------------------------------------
# overlap that ari_ov cannot see
# ---------------------------------------------------------------------------


def test_overlap_aware_metrics_see_what_hard_partition_ari_misses() -> None:
    """Omega and ONMI separate two covers that differ only in their second memberships.

    `ari_ov` keeps only comms[0] per node, so it reports perfect agreement.
    """
    cover_a = {0: [1, 2, 3, 4], 1: [5, 6, 7, 8], 2: [1, 2, 5, 6]}
    cover_b = {0: [1, 2, 3, 4], 1: [5, 6, 7, 8], 2: [3, 4, 7, 8]}

    _, ari_mean = ari_ov([comms_dict_to_nodes(cover_a), comms_dict_to_nodes(cover_b)])
    assert ari_mean == pytest.approx(1.0), 'fixture no longer isolates the blind spot'

    assert omega_index(cover_a, cover_b) < 0.5
    assert overlapping_nmi(cover_a, cover_b) < 1.0


def test_ari_ov_refuses_runs_that_place_different_nodes() -> None:
    """`ari_ov` aligns labels by sorted node, so runs that place different nodes of equal count would be misaligned."""
    run_a = {0: [1, 2], 1: [3, 4]}
    run_b = {0: [1, 2], 1: [3, 5]}
    with pytest.raises(ValueError, match='same nodes'):
        ari_ov([comms_dict_to_nodes(run_a), comms_dict_to_nodes(run_b)])
    with pytest.raises(ValueError, match='same nodes'):
        ari_ov([{'a': [0], 'b': [0]}, {'a': [0], 'b': []}])
    assert ari_ov([comms_dict_to_nodes(run_a), comms_dict_to_nodes(run_a)]) == (1.0, 1.0)


# ---------------------------------------------------------------------------
# average best-match F1
# ---------------------------------------------------------------------------


def test_average_f1_identical_covers_is_one() -> None:
    result = average_f1(TWO_BLOCKS, TWO_BLOCKS)
    assert result['average_f1'] == pytest.approx(1.0)
    assert result['detected_to_reference'] == pytest.approx(1.0)
    assert result['reference_to_detected'] == pytest.approx(1.0)


def test_average_f1_disjoint_covers_is_zero() -> None:
    assert average_f1({0: [1, 2]}, {0: [3, 4]})['average_f1'] == pytest.approx(0.0)


def test_average_f1_hand_computed_value() -> None:
    """Detected {1,2,3} against reference {1,2}: precision 2/3, recall 1, F1 = 0.8."""
    result = average_f1({0: [1, 2, 3]}, {0: [1, 2]})
    entry = result['per_detected'][0]
    assert entry['precision'] == pytest.approx(2 / 3)
    assert entry['recall'] == pytest.approx(1.0)
    assert entry['f1'] == pytest.approx(0.8)
    assert result['average_f1'] == pytest.approx(0.8)


def test_average_f1_penalises_fragmentation() -> None:
    """Splitting a reference community into singletons scores below the reference cover itself."""
    reference = {0: [1, 2, 3, 4, 5, 6]}
    fragmented = {i: [node] for i, node in enumerate([1, 2, 3, 4, 5, 6])}

    # each singleton has precision 1 but recall 1/6, so F1 = 2/7 in both directions
    result = average_f1(fragmented, reference)
    assert result['average_f1'] == pytest.approx(2 / 7)
    assert result['average_f1'] < average_f1(reference, reference)['average_f1']


def test_average_f1_is_the_mean_of_both_directions() -> None:
    detected = {0: [1, 2, 3], 1: [4, 5]}
    reference = {0: [1, 2, 3, 4], 1: [5, 6]}

    result = average_f1(detected, reference)
    assert result['average_f1'] == pytest.approx(
        0.5 * (result['detected_to_reference'] + result['reference_to_detected']),
    )


def test_average_f1_asymmetry_exposes_spurious_communities() -> None:
    """Spurious communities lower the detected-to-reference direction, and the reverse stays at 1."""
    reference = {0: list(range(10)), 1: list(range(10, 20))}
    clean = {0: list(range(10)), 1: list(range(10, 20))}
    with_junk = {**clean, **{2 + i: [100 + i, 200 + i] for i in range(8)}}

    junk_result = average_f1(with_junk, reference)
    assert junk_result['reference_to_detected'] == pytest.approx(1.0)
    assert junk_result['detected_to_reference'] < 0.3
    assert junk_result['average_f1'] < average_f1(clean, reference)['average_f1']


def test_average_f1_empty_input() -> None:
    assert average_f1({}, TWO_BLOCKS)['average_f1'] == 0.0


# ---------------------------------------------------------------------------
# pairwise stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('metric', ['omega', 'onmi', 'onmi_max'])
def test_stability_of_identical_runs_is_perfect(metric: str) -> None:
    minimum, mean = pairwise_stability([TWO_BLOCKS, TWO_BLOCKS, TWO_BLOCKS], metric=metric)
    assert minimum == pytest.approx(1.0)
    assert mean == pytest.approx(1.0)


@pytest.mark.parametrize('metric', ['omega', 'onmi', 'onmi_max'])
def test_stability_of_single_run_is_perfect(metric: str) -> None:
    assert pairwise_stability([TWO_BLOCKS], metric=metric) == (1.0, 1.0)


def test_stability_min_is_at_most_mean() -> None:
    runs = [
        {0: [1, 2, 3, 4], 1: [5, 6, 7, 8]},
        {0: [1, 2, 3, 5], 1: [4, 6, 7, 8]},
        {0: [1, 5, 6, 7], 1: [2, 3, 4, 8]},
    ]
    minimum, mean = pairwise_stability(runs, metric='omega')
    assert minimum <= mean


def test_stability_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError, match='metric must be one of'):
        pairwise_stability([TWO_BLOCKS, TWO_BLOCKS], metric='nonsense')


# ---------------------------------------------------------------------------
# checks against cdlib's reference implementations
# ---------------------------------------------------------------------------

cdlib_evaluation = pytest.importorskip(
    'cdlib.evaluation',
    reason='cdlib is an optional dev dependency used only to cross-check these metrics',
)


def _as_node_clustering(cover: dict[int, list[str]], n_nodes: int):
    import networkx as nx  # noqa: PLC0415
    from cdlib import NodeClustering  # noqa: PLC0415

    return NodeClustering(
        [list(set(members)) for members in cover.values()],
        graph=nx.complete_graph(n_nodes),
        overlap=True,
    )


# covers spanning all 30 nodes, as cdlib requires, with no community spanning every node,
# where this convention and cdlib's coincide
REFERENCE_CASES = [
    ({0: list(range(15)), 1: list(range(15, 30))}, {0: list(range(15)), 1: list(range(15, 30))}),
    ({0: list(range(15)), 1: list(range(12, 30))}, {0: list(range(14)), 1: list(range(14, 30))}),
    ({0: list(range(20)), 1: list(range(10, 30))}, {0: list(range(18)), 1: list(range(15, 30))}),
    ({0: list(range(0, 30, 2)), 1: list(range(1, 30, 2))}, {0: list(range(15)), 1: list(range(15, 30))}),
]


@pytest.mark.parametrize(('cover_a', 'cover_b'), REFERENCE_CASES)
def test_omega_matches_cdlib(cover_a: dict, cover_b: dict) -> None:
    expected = cdlib_evaluation.omega(
        _as_node_clustering(cover_a, 30),
        _as_node_clustering(cover_b, 30),
    ).score
    assert omega_index(cover_a, cover_b, nodes=list(range(30))) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(('cover_a', 'cover_b'), REFERENCE_CASES)
def test_onmi_lfk_matches_cdlib(cover_a: dict, cover_b: dict) -> None:
    expected = cdlib_evaluation.overlapping_normalized_mutual_information_LFK(
        _as_node_clustering(cover_a, 30),
        _as_node_clustering(cover_b, 30),
    ).score
    actual = overlapping_nmi(cover_a, cover_b, 'lfk', nodes=list(range(30)))
    assert actual == pytest.approx(expected, abs=1e-9)


def test_onmi_handles_degenerate_community_without_error() -> None:
    """A community spanning every node has zero entropy, and the LFK score stays defined.

    Such communities are left out of the LFK average, as cdlib's are not, so no agreement with cdlib is asserted.
    """
    nodes = list(range(20))
    with_degenerate = {0: list(range(10)), 1: nodes}
    score = overlapping_nmi(with_degenerate, with_degenerate, 'lfk')
    assert not math.isnan(score)
    assert score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# the factorized modularity_ov against the literal definition
# ---------------------------------------------------------------------------


def _modularity_ov_reference(graph, communities: dict, belonging: str = 'product') -> float:
    """Return Nicosia et al.'s (2009) Eq. 15, transcribed literally as an O(|V|^2 |C|) oracle.

    `modularity_ov` factorizes the null model, which is valid only because F is a product of per-node terms. This
    computes the double sum over all ordered node pairs, with beta_out and beta_in built from Eqs. 13-14 as written.
    """
    import math  # noqa: PLC0415

    from coverchecks.metrics.covers import comms_dict_to_nodes as _to_nodes  # noqa: PLC0415

    nodes = list(graph.nodes())
    n = len(nodes)
    m = graph.number_of_edges() * (1 if graph.is_directed() else 2)
    if m == 0 or n == 0 or not communities:
        return 0.0

    def g(value: float) -> float:
        if belonging == 'product':
            return value
        return 1.0 / (1.0 + math.exp(-(60.0 * value - 30.0)))

    node_to_comms = _to_nodes(communities)
    alpha = {node: (1.0 / len(c) if c else 0.0) for node, c in node_to_comms.items()}

    def a(node, comm) -> float:
        return alpha.get(node, 0.0) if comm in node_to_comms.get(node, []) else 0.0

    out_deg = dict(graph.out_degree()) if graph.is_directed() else dict(graph.degree())
    in_deg = dict(graph.in_degree()) if graph.is_directed() else dict(graph.degree())

    total = 0.0
    for comm in communities:
        # equations 13 and 14, the expected belonging of a link leaving i (or entering j), averaged over every node
        beta_out = {i: sum(g(a(i, comm)) * g(a(j, comm)) for j in nodes) / n for i in nodes}
        beta_in = {j: sum(g(a(i, comm)) * g(a(j, comm)) for i in nodes) / n for j in nodes}
        for i in nodes:
            for j in nodes:
                adjacency = 1.0 if graph.has_edge(i, j) else 0.0
                if not graph.is_directed() and graph.has_edge(j, i):
                    adjacency = 1.0
                actual = g(a(i, comm)) * g(a(j, comm)) * adjacency
                expected = beta_out[i] * out_deg[i] * beta_in[j] * in_deg[j] / m
                total += actual - expected
    return total / m


@pytest.mark.parametrize('belonging', ['product', 'logistic'])
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_modularity_ov_matches_the_literal_definition(seed: int, belonging: str) -> None:
    """The factorized form equals the definition it was derived from."""
    graph = nx.gnp_random_graph(40, 0.12, seed=seed, directed=True)
    communities = slpa(
        graph,
        max_iterations=15,
        threshold=0.2,
        min_community_size=3,
        max_community_size=20,
        target_size_range=(5, 12),
        random_seed=seed,
    )

    assert modularity_ov(graph, communities, belonging) == pytest.approx(
        _modularity_ov_reference(graph, communities, belonging),
        abs=1e-9,
    )


def test_modularity_ov_matches_the_definition_under_heavy_overlap() -> None:
    """Node 4 sits in three communities, so alpha = 1/3 and the belonging terms are small."""
    graph = nx.DiGraph()
    for base in (0, 5, 10):
        for i in range(base, base + 5):
            for j in range(base, base + 5):
                if i != j:
                    graph.add_edge(i, j)
    graph.add_edge(4, 5)
    graph.add_edge(9, 10)
    communities = {0: [0, 1, 2, 3, 4], 1: [4, 5, 6, 7, 8, 9], 2: [4, 10, 11, 12, 13, 14]}

    assert modularity_ov(graph, communities) == pytest.approx(
        _modularity_ov_reference(graph, communities),
        abs=1e-9,
    )


# ---------------------------------------------------------------------------
# Nicosia's own axioms
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'graph',
    [
        nx.karate_club_graph().to_directed(),
        nx.gnp_random_graph(120, 0.06, seed=3, directed=True),
        nx.gnp_random_graph(80, 0.15, seed=9, directed=True),
    ],
    ids=['karate', 'sparse-random', 'dense-random'],
)
def test_single_community_scores_exactly_zero(graph) -> None:
    """One community holding every node scores zero, Nicosia et al.'s (2009) condition (i) of their Section 3.1.

    The condition fails if the null term uses the edge's own belonging coefficient, not the expected ones of
    Eqs. 13-14, and is summed only along existing edges.
    """
    assert modularity_ov(graph, {0: list(graph.nodes())}) == pytest.approx(0.0, abs=1e-9)


def test_degenerate_covers_do_not_beat_real_structure() -> None:
    """The planted blocks score above one community, the singletons, and one community per edge."""
    graph = nx.DiGraph()
    for b in range(4):
        for i in range(25):
            for j in range(25):
                if i != j:
                    graph.add_edge(b * 25 + i, b * 25 + j)
    for b in range(4):
        graph.add_edge(b * 25, ((b + 1) % 4) * 25)

    planted = {b: [b * 25 + i for i in range(25)] for b in range(4)}
    real = modularity_ov(graph, planted)

    assert real > modularity_ov(graph, {0: list(graph.nodes())})
    assert real > modularity_ov(graph, {i: [n] for i, n in enumerate(graph.nodes())})
    assert real > modularity_ov(graph, {i: [u, v] for i, (u, v) in enumerate(graph.edges())})


def test_belonging_forms_agree_on_a_partition_and_differ_on_a_cover() -> None:
    """The belonging form F matters only where a node is in more than one community.

    On a partition every alpha is 1, so the product and the logistic both give 1, but at three memberships the
    logistic returns 2e-9.
    """
    graph = nx.gnp_random_graph(60, 0.12, seed=5, directed=True)
    partition = {0: list(range(30)), 1: list(range(30, 60))}
    overlapping = {0: list(range(40)), 1: list(range(20, 60)), 2: list(range(10, 50))}

    assert modularity_ov(graph, partition) == pytest.approx(
        modularity_ov(graph, partition, 'logistic'), abs=1e-12,
    )
    assert modularity_ov(graph, overlapping) > modularity_ov(graph, overlapping, 'logistic')


def test_unknown_belonging_form_is_rejected() -> None:
    graph = nx.gnp_random_graph(20, 0.2, seed=1, directed=True)
    with pytest.raises(ValueError, match='belonging must be'):
        modularity_ov(graph, {0: list(graph.nodes())}, 'max')


def test_modularity_ov_tolerates_nodes_in_no_community() -> None:
    import networkx as nx  # noqa: PLC0415

    from coverchecks.metrics.overlapping_modularity import modularity_ov  # noqa: PLC0415

    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0), (2, 99), (99, 98)])
    communities = {0: [0, 1, 2]}  # 98 and 99 belong to nothing

    assert isinstance(modularity_ov(graph, communities), float)


# ---------------------------------------------------------------------------
# modularity_ov's belonging table stays sparse
#
# a dense table, one entry per (node, community) pair, takes O(|V| x |C|) memory for a lookup that reads only a
# node's own communities, about 26 GB on gnutella (62,586 nodes, about 4,472 communities)
# ---------------------------------------------------------------------------


def test_modularity_ov_does_not_materialise_absent_memberships() -> None:
    """Peak allocation scales with memberships, not with nodes times communities."""
    # 300 nodes in 60 disjoint communities, 18,000 entries dense and 300 sparse
    graph = nx.DiGraph()
    communities = {}
    for c in range(60):
        members = list(range(c * 5, c * 5 + 5))
        communities[c] = members
        for u in members:
            for v in members:
                if u != v:
                    graph.add_edge(u, v)

    tracemalloc.start()
    modularity_ov(graph, communities)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # a dense 300 x 60 table alone is about 1.5 MB of dict entries, and a sparse one a few KB,
    # so 1 MB leaves headroom for everything else the function allocates
    assert peak < 1_000_000, f'peak {peak:,} bytes suggests a dense belonging table'



# --- the sampled Omega estimator ----------------------------------------------------------

def test_sampled_omega_tracks_the_exact_index() -> None:
    """The sampled estimate agrees with the exact index where both can run.

    The covers are a planted cover and a noisy copy of it, which puts Omega away from either end of its range.
    """
    rng = random.Random(7)
    truth = {c: list(range(c * 40, (c + 1) * 40)) for c in range(12)}
    noisy = {c: [v if rng.random() > 0.2 else rng.randrange(480) for v in members]
             for c, members in truth.items()}
    nodes = list(range(480))

    exact = omega_index(truth, noisy, nodes=nodes)
    estimate = omega_index_sampled(truth, noisy, nodes=nodes, samples=200_000, seed=1)
    assert estimate.omega == pytest.approx(exact, abs=0.01)
    assert estimate.low <= exact <= estimate.high
    assert estimate.low < estimate.omega < estimate.high


def test_sampled_omega_is_reproducible_from_its_seed() -> None:
    cover_a = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}
    cover_b = {0: [0, 1, 2], 1: [3, 4, 5, 6, 7]}
    nodes = list(range(8))
    first = omega_index_sampled(cover_a, cover_b, nodes=nodes, samples=5_000, seed=3)
    second = omega_index_sampled(cover_a, cover_b, nodes=nodes, samples=5_000, seed=3)
    assert first == second
    other = omega_index_sampled(cover_a, cover_b, nodes=nodes, samples=5_000, seed=4)
    assert other.omega != first.omega, 'a different seed must draw different pairs'


def test_sampled_omega_narrows_as_the_draw_grows() -> None:
    rng = random.Random(11)
    truth = {c: list(range(c * 30, (c + 1) * 30)) for c in range(10)}
    noisy = {c: [v if rng.random() > 0.3 else rng.randrange(300) for v in members]
             for c, members in truth.items()}
    nodes = list(range(300))
    narrow = omega_index_sampled(truth, noisy, nodes=nodes, samples=20_000, seed=5)
    wide = omega_index_sampled(truth, noisy, nodes=nodes, samples=400_000, seed=5)
    assert (wide.high - wide.low) < (narrow.high - narrow.low)


def test_sampled_omega_refuses_a_degenerate_node_set() -> None:
    """There are no pairs to draw from fewer than two nodes."""
    with pytest.raises(ValueError, match='at least two nodes'):
        omega_index_sampled({0: [0]}, {0: [0]}, nodes=[0])
    with pytest.raises(ValueError, match='samples must be positive'):
        omega_index_sampled({0: [0, 1]}, {0: [0, 1]}, nodes=[0, 1], samples=0)


def test_sampled_omega_reports_what_it_sampled_from() -> None:
    """The estimate records the pairs drawn and the total they were drawn from."""
    nodes = list(range(100))
    estimate = omega_index_sampled({0: nodes}, {0: nodes}, nodes=nodes, samples=1_000, seed=2)
    assert estimate.total_pairs == 100 * 99 // 2
    assert estimate.samples == 1_000
