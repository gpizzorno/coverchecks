"""Tests for the DBLP subsamples (`coverchecks.benchmarks.dblp`), their reciprocation, and their acceptance screen."""

from __future__ import annotations

import networkx as nx

from coverchecks.benchmarks.dblp import (
    MIN_ACCEPTED_COMMUNITIES_FLOOR,
    MIN_ACCEPTED_NODES,
    DblpSubsample,
    load_subsample,
    select_communities,
)

# members each community shares with its predecessor
# one would give 1.83 percent overlap, which the screen rejects
SHARED_PER_PAIR = 5


def _sample(n_nodes: int = 600, n_comms: int = 12) -> DblpSubsample:
    """Build a synthetic subsample that passes the screen, with overlapping members per pair."""
    graph = nx.DiGraph()
    truth = {}
    per = n_nodes // n_comms
    for c in range(n_comms):
        members = list(range(c * per, (c + 1) * per))
        for i in members:
            for j in members:
                if i != j:
                    graph.add_edge(i, j)
        if c:
            members.extend(range((c - 1) * per, (c - 1) * per + SHARED_PER_PAIR))
        truth[c] = sorted(set(members))
    # the screen's community floor is relative to `max_communities`, which otherwise defaults to 60
    return DblpSubsample(graph=graph, ground_truth=truth, seed_community=0,
                         params={'max_communities': n_comms})


def test_edges_are_reciprocated_by_the_loader(tmp_path) -> None:
    """Undirected input arrives as both directions, without which DQ, LQ, and Q_dwo are undefined."""
    sample = _sample()
    path = sample.save(tmp_path / 's.json.gz')
    loaded = load_subsample(path)
    for u, v in loaded.graph.edges():
        assert loaded.graph.has_edge(v, u)


def test_reciprocity_is_exactly_100_percent() -> None:
    """The Q_wo == Q_dwo oracle holds only on a perfectly reciprocal graph."""
    assert _sample().stats()['reciprocity_pct'] == 100.0


def test_round_trip_preserves_graph_and_truth(tmp_path) -> None:
    sample = _sample()
    loaded = load_subsample(sample.save(tmp_path / 's.json.gz'))
    assert set(loaded.graph.edges()) == set(sample.graph.edges())
    assert loaded.ground_truth == sample.ground_truth


def test_overlap_is_reported() -> None:
    stats = _sample().stats()
    assert stats['overlap_pct'] > 0
    assert stats['mean_memberships'] > 1.0


def test_screen_rejects_a_tiny_subsample() -> None:
    tiny = _sample(n_nodes=40, n_comms=4)
    assert tiny.graph.number_of_nodes() < MIN_ACCEPTED_NODES
    ok, why = tiny.accepted()
    assert not ok
    assert 'nodes' in why


def test_screen_rejects_a_zero_overlap_subsample() -> None:
    """A reference cover without overlap is rejected, whatever its size."""
    graph = nx.DiGraph()
    truth = {}
    for c in range(MIN_ACCEPTED_COMMUNITIES_FLOOR + 9):
        members = list(range(c * 60, c * 60 + 60))
        for i in members:
            for j in members:
                if i != j:
                    graph.add_edge(i, j)
        truth[c] = members
    ok, why = DblpSubsample(graph=graph, ground_truth=truth, seed_community=0,
                            params={'max_communities': len(truth)}).accepted()
    assert not ok
    assert 'overlap' in why


def test_screen_accepts_a_good_subsample() -> None:
    assert _sample().accepted()[0]


def test_snowball_starts_from_its_seed_and_grows() -> None:
    """Selection includes the seed community and adds communities that share members with those already chosen."""
    pool = [{1, 2, 3, 4}, {3, 4, 5, 6}, {5, 6, 7, 8}, {90, 91, 92, 93}]
    chosen = select_communities(pool, 0, min_shared=2, max_communities=4)
    assert chosen[0] == 0
    assert 3 not in chosen  # disjoint from everything reachable
    assert set(chosen) <= {0, 1, 2}


def test_snowball_respects_max_communities() -> None:
    pool = [set(range(i * 5, i * 5 + 10)) for i in range(20)]
    assert len(select_communities(pool, 0, min_shared=2, max_communities=5)) == 5


# ---------------------------------------------------------------------------
# partition references
# ---------------------------------------------------------------------------


def _overlapping_sample():
    """Build two venues sharing nodes 3 and 4, with most of node 3's edges in venue A and of node 4's in venue B."""
    import networkx as nx  # noqa: PLC0415

    from coverchecks.benchmarks.dblp import DblpSubsample  # noqa: PLC0415

    graph = nx.DiGraph()
    edges = [(0, 1), (1, 2), (0, 2), (3, 0), (3, 1), (3, 5), (4, 5), (4, 6), (4, 2), (5, 6)]
    for u, v in edges:
        graph.add_edge(u, v)
        graph.add_edge(v, u)
    truth = {0: [0, 1, 2, 3, 4], 1: [3, 4, 5, 6]}
    return DblpSubsample(graph=graph, ground_truth=truth, seed_community=0,
                         params={'max_communities': 2})


def test_a_collapsed_reference_is_a_partition_chosen_by_edges() -> None:
    from coverchecks.benchmarks.dblp import PARTITION_REFERENCE, collapse_to_partition  # noqa: PLC0415

    collapsed = collapse_to_partition(_overlapping_sample())
    placed = [n for members in collapsed.ground_truth.values() for n in members]

    assert sorted(placed) == list(range(7)), 'every node placed exactly once'
    assert 3 in collapsed.ground_truth[0], 'two of its three edges are in venue A'
    assert 4 in collapsed.ground_truth[1], 'two of its three edges are in venue B'
    assert collapsed.params['reference'] == PARTITION_REFERENCE
    assert collapsed.graph is _overlapping_sample().graph or \
        set(collapsed.graph.edges()) == set(_overlapping_sample().graph.edges())


def test_a_partition_reference_is_not_rejected_for_having_no_overlap() -> None:
    from coverchecks.benchmarks.dblp import collapse_to_partition  # noqa: PLC0415

    sample = _overlapping_sample()
    collapsed = collapse_to_partition(sample)

    assert collapsed.stats()['overlap_pct'] == 0.0
    _ok, why = collapsed.accepted()
    assert 'overlap' not in why, 'only the overlap screen is waived'


def test_a_subsample_drawn_twice_is_rejected_the_second_time(tmp_path, monkeypatch) -> None:
    """Two seed communities can grow into the identical subsample, and the second is not kept."""
    from coverchecks.benchmarks import dblp  # noqa: PLC0415

    same, other = _sample(), _sample(n_nodes=700)
    monkeypatch.setattr(dblp, 'load_communities', lambda _data_dir: [set()] * 3)
    monkeypatch.setattr(dblp, 'build_subsample',
                        lambda _data_dir, seed, **_kw: {0: same, 1: same, 2: other}[seed])
    monkeypatch.setattr(dblp.random.Random, 'shuffle', lambda _self, order: order.sort())
    written = dblp.build_subsamples(tmp_path, tmp_path / 'out', n=2)
    assert [path.name.split('seed')[1] for path in written] == ['0.json.gz', '2.json.gz']
