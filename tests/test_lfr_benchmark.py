"""Tests for the directed LFR generator with planted overlapping communities.

The tests check the properties a caller reads off `describe()`, and Leiden's recovery of the planted cover at low mu
checks that the structure is planted at all.
"""

from __future__ import annotations

import random

import igraph as ig
import leidenalg
import networkx as nx
import pytest

from coverchecks.benchmarks import generate_lfr, load_lfr
from coverchecks.metrics.average_best_match_f1 import average_f1
from coverchecks.metrics.omega_index import omega_index


def _leiden(graph: nx.DiGraph) -> dict[int, list[int]]:
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    igraph_graph = ig.Graph(
        n=len(nodes),
        edges=[(index[u], index[v]) for u, v in graph.edges() if u != v],
        directed=True,
    )
    partition = leidenalg.find_partition(igraph_graph, leidenalg.ModularityVertexPartition, seed=42)
    return {i: [nodes[j] for j in part] for i, part in enumerate(partition) if part}


# ---------------------------------------------------------------------------
# the planted structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mu', [0.1, 0.2])
def test_a_competent_detector_recovers_the_planted_structure(mu: float) -> None:
    """Leiden, used here only as a check on the generator, recovers the planted cover at low mixing."""
    benchmark = generate_lfr(n_nodes=600, mu=mu, on=0, om=2, seed=7)
    detected = _leiden(benchmark.graph)

    assert average_f1(detected, benchmark.ground_truth)['average_f1'] > 0.6
    assert omega_index(detected, benchmark.ground_truth) > 0.4


def test_higher_mixing_makes_the_problem_harder() -> None:
    easy = generate_lfr(n_nodes=600, mu=0.1, on=0, seed=11)
    hard = generate_lfr(n_nodes=600, mu=0.7, on=0, seed=11)

    easy_score = average_f1(_leiden(easy.graph), easy.ground_truth)['average_f1']
    hard_score = average_f1(_leiden(hard.graph), hard.ground_truth)['average_f1']

    assert easy_score > hard_score


# ---------------------------------------------------------------------------
# the planted cover against the request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(('on', 'om'), [(0, 2), (100, 2), (250, 3)])
def test_overlap_is_exactly_as_requested(on: int, om: int) -> None:
    """Overlapping nodes land in `om` communities each, and every other node in exactly one."""
    benchmark = generate_lfr(n_nodes=500, mu=0.2, on=on, om=om, seed=3)

    counts: dict[int, int] = {}
    for members in benchmark.ground_truth.values():
        for node in members:
            counts[node] = counts.get(node, 0) + 1

    assert len(counts) == 500, 'every node must be in the cover'
    assert sum(1 for c in counts.values() if c > 1) == on
    assert all(c in (1, om) for c in counts.values())


def test_community_sizes_respect_their_bounds() -> None:
    """No community falls outside the requested bounds.

    Sizes are trimmed to land on the total exactly, since drawing until the total is reached leaves a short last
    community.
    """
    benchmark = generate_lfr(n_nodes=1000, mu=0.2, on=0, min_community=40, max_community=90, seed=5)

    sizes = [len(m) for m in benchmark.ground_truth.values()]
    assert min(sizes) >= 40
    assert max(sizes) <= 90


def test_sizes_that_cannot_fit_the_bounds_are_refused() -> None:
    """Too few nodes for one community, or a remainder below the minimum with all communities at the cap, is refused."""
    from coverchecks.benchmarks.lfr import _community_sizes  # noqa: PLC0415

    with pytest.raises(ValueError, match='cannot fill one community'):
        _community_sizes(5, 2.0, 10, 20, random.Random(0))
    with pytest.raises(ValueError, match='every community is at max_community'):
        _community_sizes(25, 2.0, 10, 10, random.Random(0))


def test_realised_mixing_tracks_the_request() -> None:
    """The realized mixing stays within 0.07 of the requested mu.

    Internal stubs are capped at what a community can absorb. Uncapped, power-law hubs ask for more internal partners
    than their community has members, and a requested mu of 0.20 realizes at about 0.27.
    """
    for mu in (0.1, 0.3, 0.5):
        realised = generate_lfr(n_nodes=800, mu=mu, on=0, seed=13).describe()['realised_mu']
        assert abs(realised - mu) < 0.07, f'requested {mu}, realised {realised}'


def test_graph_is_directed_and_not_symmetric() -> None:
    """DQ, LQ, and DLPA all need asymmetric arcs, and a symmetrized graph makes them vacuous."""
    benchmark = generate_lfr(n_nodes=400, mu=0.2, on=0, seed=17)

    assert benchmark.graph.is_directed()
    assert benchmark.describe()['reciprocity_pct'] < 50.0


def test_reciprocity_can_be_raised_deliberately() -> None:
    """The reciprocity of the wiki-topcats subsamples, 28 to 43 percent, is far above a configuration model's."""
    plain = generate_lfr(n_nodes=400, mu=0.2, on=0, reciprocity=0.0, seed=19)
    boosted = generate_lfr(n_nodes=400, mu=0.2, on=0, reciprocity=0.6, seed=19)

    assert boosted.describe()['reciprocity_pct'] > plain.describe()['reciprocity_pct'] + 20


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


def test_weights_carry_community_signal() -> None:
    """Internal edges are heavier than external ones, so the weights carry the community signal."""
    import statistics  # noqa: PLC0415

    benchmark = generate_lfr(n_nodes=600, mu=0.3, on=180, om=2, weighted=True, seed=42)
    node_comms: dict = {}
    for comm, members in benchmark.ground_truth.items():
        for node in members:
            node_comms.setdefault(node, set()).add(comm)

    internal, external = [], []
    for u, v, data in benchmark.graph.edges(data=True):
        shared = node_comms.get(u, set()) & node_comms.get(v, set())
        (internal if shared else external).append(data['weight'])

    assert statistics.fmean(internal) > 1.5 * statistics.fmean(external)


def test_weight_mu_of_one_half_removes_the_signal() -> None:
    """A `weight_mu` of 0.5 gives internal and external weights the same mean, and warns."""
    import statistics  # noqa: PLC0415

    with pytest.warns(UserWarning, match='no community signal'):
        benchmark = generate_lfr(n_nodes=600, mu=0.3, on=180, om=2, weighted=True,
                                 weight_mu=0.5, seed=42)
    node_comms: dict = {}
    for comm, members in benchmark.ground_truth.items():
        for node in members:
            node_comms.setdefault(node, set()).add(comm)

    internal, external = [], []
    for u, v, data in benchmark.graph.edges(data=True):
        shared = node_comms.get(u, set()) & node_comms.get(v, set())
        (internal if shared else external).append(data['weight'])

    ratio = statistics.fmean(internal) / statistics.fmean(external)
    assert 0.9 < ratio < 1.1


def test_the_weight_signal_does_not_depend_on_mu() -> None:
    """The weights are held constant across a mu sweep, so the two are separable."""
    import statistics  # noqa: PLC0415

    ratios = []
    for mu in (0.3, 0.6):
        benchmark = generate_lfr(n_nodes=600, mu=mu, on=0, weighted=True, seed=42)
        node_comms: dict = {}
        for comm, members in benchmark.ground_truth.items():
            for node in members:
                node_comms.setdefault(node, set()).add(comm)
        internal, external = [], []
        for u, v, data in benchmark.graph.edges(data=True):
            shared = node_comms.get(u, set()) & node_comms.get(v, set())
            (internal if shared else external).append(data['weight'])
        ratios.append(statistics.fmean(internal) / statistics.fmean(external))

    assert all(r > 1.5 for r in ratios), f'weights lost their signal: contrasts {ratios}'
    assert abs(ratios[0] - ratios[1]) < 0.5, f'contrast tracks mu: {ratios}'


def test_weight_mu_above_one_half_inverts_the_signal_and_warns() -> None:
    """Above 0.5 external edges are heavier than internal ones, and the generator warns."""
    import statistics  # noqa: PLC0415

    with pytest.warns(UserWarning, match='an inverted community signal'):
        benchmark = generate_lfr(n_nodes=600, mu=0.3, on=0, weighted=True,
                                 weight_mu=0.7, seed=42)

    node_comms: dict = {}
    for comm, members in benchmark.ground_truth.items():
        for node in members:
            node_comms.setdefault(node, set()).add(comm)
    internal, external = [], []
    for u, v, data in benchmark.graph.edges(data=True):
        shared = node_comms.get(u, set()) & node_comms.get(v, set())
        (internal if shared else external).append(data['weight'])

    assert statistics.fmean(internal) < statistics.fmean(external)


@pytest.mark.parametrize('mu', [0.3, 0.6])
def test_the_recorded_weight_mu_is_the_one_used(mu: float) -> None:
    """`params['weight_mu']` records the value the weights were drawn with, 0.3 by default, not `mu`."""
    benchmark = generate_lfr(n_nodes=600, mu=mu, on=0, weighted=True, seed=42)

    assert benchmark.params['weight_mu'] == pytest.approx(0.3)
    # the expected contrast is (1 - 0.3) / 0.3, and with base weights drawn identically on both sides the realized
    # contrast sits near it whatever mu is
    assert benchmark.describe()['weight_contrast'] == pytest.approx(0.7 / 0.3, rel=0.15)


def test_an_explicit_weight_mu_is_recorded_as_given() -> None:
    benchmark = generate_lfr(n_nodes=600, mu=0.6, on=0, weighted=True, weight_mu=0.2, seed=42)

    assert benchmark.params['weight_mu'] == pytest.approx(0.2)
    assert benchmark.describe()['weight_contrast'] == pytest.approx(0.8 / 0.2, rel=0.15)


def test_an_unweighted_graph_records_no_weight_channel() -> None:
    benchmark = generate_lfr(n_nodes=300, mu=0.4, on=0, weighted=False, seed=42)
    described = benchmark.describe()

    assert benchmark.params['weight_mu'] is None
    assert 'realised_weight_mu' not in described
    assert 'weight_contrast' not in described


def test_the_realised_weight_share_depends_on_the_topology() -> None:
    """`weight_mu` is a contrast, so the external share of strength moves with mu.

    With internal edges scaled by 2(1 - w), external ones by 2w, and base weights drawn identically, the external share
    of total weight is w m / ((1 - w)(1 - m) + w m) for a realized mixing m, which equals w only at m = 0.5.
    """
    shares = {}
    for mu in (0.3, 0.6):
        benchmark = generate_lfr(n_nodes=800, mu=mu, on=0, weighted=True, seed=7)
        described = benchmark.describe()
        realised_mu = described['realised_mu']
        w = benchmark.params['weight_mu']
        expected = w * realised_mu / ((1 - w) * (1 - realised_mu) + w * realised_mu)
        assert described['realised_weight_mu'] == pytest.approx(expected, abs=0.04)
        shares[mu] = described['realised_weight_mu']

    assert shares[0.6] > shares[0.3] + 0.1, f'share did not move with mu: {shares}'


def test_the_deposited_weighted_suite_describes_itself_correctly() -> None:
    """Each stored graph of the weighted suite records the contrast its edges show, and the realized figures."""
    import gzip  # noqa: PLC0415
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    paths = sorted(Path('data/lfr-benchmarks').glob('wlfr_*.json.gz'))
    if not paths:
        pytest.skip('weighted suite not present')  # ty: ignore[too-many-positional-arguments]

    for path in paths:
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            payload = json.load(handle)
        w = payload['params']['weight_mu']
        benchmark = load_lfr(path)
        described = benchmark.describe()
        assert described['weight_contrast'] == pytest.approx((1 - w) / w, rel=0.15), path.name
        assert payload['stats']['weight_contrast'] == described['weight_contrast'], path.name
        assert payload['stats']['realised_weight_mu'] == described['realised_weight_mu'], path.name


def test_weighted_graphs_carry_weights_and_unweighted_ones_do_not() -> None:
    weighted = generate_lfr(n_nodes=300, mu=0.2, on=0, weighted=True, seed=23)
    plain = generate_lfr(n_nodes=300, mu=0.2, on=0, weighted=False, seed=23)

    assert all('weight' in d for _, _, d in weighted.graph.edges(data=True))
    assert not any('weight' in d for _, _, d in plain.graph.edges(data=True))
    assert len({d['weight'] for _, _, d in weighted.graph.edges(data=True)}) > 1


# ---------------------------------------------------------------------------
# determinism and round trips
# ---------------------------------------------------------------------------


def test_same_seed_gives_the_same_benchmark() -> None:
    first = generate_lfr(n_nodes=400, mu=0.25, on=80, seed=29)
    second = generate_lfr(n_nodes=400, mu=0.25, on=80, seed=29)

    assert sorted(first.graph.edges()) == sorted(second.graph.edges())
    assert sorted(sorted(m) for m in first.ground_truth.values()) == sorted(
        sorted(m) for m in second.ground_truth.values()
    )


def test_the_global_random_state_is_left_alone() -> None:
    random.seed(1234)
    before = random.random()
    random.seed(1234)
    generate_lfr(n_nodes=200, mu=0.2, on=0, seed=31)

    assert random.random() == before


@pytest.mark.parametrize('weighted', [False, True])
def test_save_and_load_round_trip(tmp_path, *, weighted: bool) -> None:
    benchmark = generate_lfr(n_nodes=300, mu=0.2, on=60, weighted=weighted, seed=37)
    restored = load_lfr(benchmark.save(tmp_path / 'b.json.gz'))

    assert sorted(restored.graph.edges()) == sorted(benchmark.graph.edges())
    assert restored.graph.number_of_nodes() == benchmark.graph.number_of_nodes()
    assert restored.ground_truth == benchmark.ground_truth
    if weighted:
        assert all('weight' in d for _, _, d in restored.graph.edges(data=True))


# ---------------------------------------------------------------------------
# guardrails
# ---------------------------------------------------------------------------


def test_infeasible_degree_and_community_sizes_warn() -> None:
    """A hub cannot have more internal neighbours than its community has members.

    Unwarned, it shows up as a realized mu well above the requested one.
    """
    with pytest.warns(UserWarning, match='internal neighbours'):
        generate_lfr(n_nodes=400, mu=0.1, on=0, average_degree=20, max_degree=200,
                     min_community=20, max_community=40, seed=41)


@pytest.mark.parametrize(('kwargs', 'match'), [
    ({'mu': 1.5}, 'mu must be in'),
    ({'on': 5000}, 'cannot exceed'),
    ({'on': 100, 'om': 1}, 'om must be at least 2'),
])
def test_invalid_parameters_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        generate_lfr(n_nodes=300, **kwargs)
