"""Tests for the reference-free diagnostics (`coverchecks.diagnostics`) and the arithmetic of what they report."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.diagnostics import (
    ALL_ARMS,
    DEBRIS_SIZE,
    DEFAULT_ARMS,
    OMEGA_SAMPLE_SEED,
    SIZE_FLOOR,
    cover_filename,
    describe_cover,
    hub_placement,
    identity,
    load_cover,
    load_existing,
    omega_cost_gib,
    oslom_depth,
    parse_arms,
    run_arm,
    save_cover,
    seed_quality,
    stability_or_reason,
    strip_weights,
)
from coverchecks.metrics.omega_index import omega_index_sampled
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo


@pytest.fixture
def star() -> nx.DiGraph:
    """Return a hub with nine spokes, plus one disconnected pair, all weighted."""
    graph = nx.DiGraph()
    for spoke in range(1, 10):
        graph.add_edge('hub', f'n{spoke}', weight=spoke)
    graph.add_edge('a', 'b', weight=3)
    return graph


def test_strip_weights_removes_the_weight_attribute(star: nx.DiGraph) -> None:
    stripped = strip_weights(star)
    assert all('weight' not in d for _, _, d in stripped.edges(data=True))


def test_strip_weights_keeps_every_node_and_edge(star: nx.DiGraph) -> None:
    stripped = strip_weights(star)
    assert set(stripped.nodes()) == set(star.nodes())
    assert set(stripped.edges()) == set(star.edges())


def test_strip_weights_keeps_other_edge_attributes() -> None:
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', weight=2, kind='wrote_to')
    assert strip_weights(graph)['a']['b'] == {'kind': 'wrote_to'}


def test_strip_weights_keeps_node_attributes() -> None:
    graph = nx.DiGraph()
    graph.add_node('a', label='Lay')
    graph.add_edge('a', 'b', weight=1)
    assert strip_weights(graph).nodes['a']['label'] == 'Lay'


def test_strip_weights_does_not_mutate_the_original(star: nx.DiGraph) -> None:
    strip_weights(star)
    assert star['hub']['n1']['weight'] == 1


def test_strip_weights_leaves_an_unweighted_graph_unchanged() -> None:
    graph = nx.DiGraph([('a', 'b'), ('b', 'c')])
    assert set(strip_weights(graph).edges()) == set(graph.edges())


def test_describe_cover_counts_communities_and_debris(star: nx.DiGraph) -> None:
    cover = {0: [f'n{i}' for i in range(1, 9)], 1: ['a', 'b']}
    stats = describe_cover(star, cover)
    assert stats['k'] == 2
    # the two-member community is at or below DEBRIS_SIZE, and the eight-member one is not
    assert stats['debris_pct'] == 50.0


def test_describe_cover_debris_and_floor_are_different_questions(star: nx.DiGraph) -> None:
    """A community can be neither very small nor above the reporting floor."""
    assert DEBRIS_SIZE < SIZE_FLOOR
    stats = describe_cover(star, {0: [f'n{i}' for i in range(1, 8)]})  # 7 members
    assert stats['debris_pct'] == 0.0
    assert stats['k_above_floor'] == 0


def test_describe_cover_coverage_is_over_graph_nodes_not_cover_members(
    star: nx.DiGraph,
) -> None:
    stats = describe_cover(star, {0: ['hub', 'n1']})
    assert star.number_of_nodes() == 12
    assert stats['coverage_pct'] == pytest.approx(2 / 12 * 100, abs=1e-12)


def test_describe_cover_overlap_counts_nodes_in_more_than_one_community(
    star: nx.DiGraph,
) -> None:
    """Overlap is the share of placed nodes in more than one community."""
    stats = describe_cover(star, {0: ['hub', 'n1'], 1: ['hub', 'n2']})
    assert stats['overlap_pct'] == pytest.approx(1 / 3 * 100, abs=1e-12)
    assert stats['memberships_per_node'] == pytest.approx(4 / 3, abs=1e-12)


def test_describe_cover_handles_an_empty_cover(star: nx.DiGraph) -> None:
    """A method that places no node gives zero everywhere, not a ZeroDivisionError."""
    stats = describe_cover(star, {})
    assert stats['k'] == 0
    assert stats['debris_pct'] == 0.0
    assert stats['overlap_pct'] == 0.0
    assert stats['coverage_pct'] == 0.0


def test_hub_placement_finds_the_hub_by_degree(star: nx.DiGraph) -> None:
    report = hub_placement(star, {0: ['hub'] + [f'n{i}' for i in range(1, 10)]})
    assert report['hubs'][0]['node'] == 'hub'
    assert report['hubs'][0]['degree'] == 9


def test_hub_placement_counts_unplaced_hubs(star: nx.DiGraph) -> None:
    """A hub that the significance test leaves unplaced, Mall et al.'s failure mode, is counted."""
    report = hub_placement(star, {0: ['a', 'b']})
    assert report['unplaced_hubs'] > 0
    assert report['hubs'][0]['n_memberships'] == 0


def test_hub_placement_reports_the_community_sizes_of_a_placed_hub(star: nx.DiGraph) -> None:
    report = hub_placement(star, {0: ['hub', 'n1', 'n2'], 1: ['hub', 'n3']})
    assert report['hubs'][0]['n_memberships'] == 2
    assert report['hubs'][0]['community_sizes'] == [3, 2]


def test_unplaced_hubs_spans_the_reported_set_not_just_the_top_node(star: nx.DiGraph) -> None:
    """`unplaced_hubs` counts across the top HUBS_REPORTED nodes, not the highest-degree one.

    On this fixture a cover placing the hub and three spokes still leaves six of the top ten unplaced.
    """
    report = hub_placement(star, {0: ['hub', 'n1', 'n2'], 1: ['hub', 'n3']})
    assert report['hubs'][0]['n_memberships'] == 2  # the hub itself is placed
    assert report['unplaced_hubs'] == 6  # but six of the top ten are not


def test_hub_placement_truncates_long_node_labels() -> None:
    graph = nx.DiGraph()
    long_name = 'x' * 100
    graph.add_edges_from([(long_name, 'b'), (long_name, 'c')])  # the long label is the top hub
    report = hub_placement(graph, {0: [long_name, 'b', 'c']})
    assert len(report['hubs'][0]['node']) == 40


# --- configuration selection and resume -----------------------------------------------------------


def test_every_arm_is_named() -> None:
    """Eight configurations, the unweighted and the weighted configuration of each of four methods."""
    assert ALL_ARMS == ('unweighted:oslom', 'unweighted:slpa',
                        'unweighted:ego_splitting', 'unweighted:cd_dawn',
                        'weighted:oslom', 'weighted:slpa',
                        'weighted:ego_splitting', 'weighted:cd_dawn')


def test_no_arms_requested_means_the_original_four() -> None:
    """Without a request, the diagnostics run OSLOM's and SLPA's four configurations, not all eight of `ALL_ARMS`."""
    assert parse_arms(None) == parse_arms(list(DEFAULT_ARMS))
    assert [method for _, method in parse_arms(None)] == ['oslom', 'slpa', 'oslom', 'slpa']


def test_arms_resolve_to_weight_and_method() -> None:
    assert parse_arms(['weighted:slpa']) == [(True, 'slpa')]
    assert parse_arms(['unweighted:oslom']) == [(False, 'oslom')]


def test_arms_keep_the_order_they_were_asked_for() -> None:
    assert parse_arms(['weighted:slpa', 'unweighted:oslom']) == [(True, 'slpa'), (False, 'oslom')]


@pytest.mark.parametrize('name', ['weighted:leiden', 'oslom', 'weighted', 'Weighted:slpa', ''])
def test_an_unknown_arm_is_refused_with_the_valid_names(name: str) -> None:
    with pytest.raises(ValueError, match='Choose from'):
        parse_arms([name])


def test_identity_separates_the_things_that_are_different_runs() -> None:
    """Graph, weight configuration, method, and threshold each make a distinct measurement."""
    base = {'graph': 'enron', 'arm': 'weighted', 'method': 'slpa', 'threshold': 0.15}
    assert identity(base) == ('enron', 'weighted', 'slpa', 0.15)
    for field, other in (
        ('graph', 'advogato'),
        ('arm', 'unweighted'),
        ('method', 'oslom'),
        ('threshold', 0.2),
    ):
        assert identity({**base, field: other}) != identity(base), f'{field} must change the identity'


def test_loading_a_run_that_does_not_exist_yet(tmp_path: Path) -> None:
    assert load_existing(tmp_path / 'absent.json') == []


def test_loading_returns_the_recorded_arms(tmp_path: Path) -> None:
    path = tmp_path / 'out.json'
    path.write_text(json.dumps([{'graph': 'enron', 'arm': 'weighted', 'method': 'slpa', 'threshold': 0.15}]))

    assert len(load_existing(path)) == 1


def test_a_truncated_output_file_starts_fresh_rather_than_raising(tmp_path: Path) -> None:
    """A job killed mid-write leaves invalid JSON, which is discarded rather than raised on."""
    path = tmp_path / 'out.json'
    path.write_text('[{"graph": "enron", "arm": "weig')

    assert load_existing(path) == []


# --- the Omega guard ------------------------------------------------------------------------


def test_omega_cost_is_quadratic_in_community_size() -> None:
    """Omega's cost is in the largest community, not in `k`."""
    many_small = {i: list(range(i * 10, i * 10 + 10)) for i in range(100)}
    one_large = {0: list(range(1000))}

    small_pairs, _ = omega_cost_gib([many_small])
    large_pairs, _ = omega_cost_gib([one_large])

    assert small_pairs == 100 * 45
    assert large_pairs == 1000 * 999 // 2
    assert large_pairs > 100 * small_pairs


@pytest.mark.usefixtures('sampling_only')
def test_a_degenerate_cover_records_why_stability_was_not_computed() -> None:
    """A skipped stability records the pair count and the memory estimate that exceeded the budget."""
    huge = {0: list(range(60_000))}
    record = stability_or_reason([huge, huge])

    assert 'omega_mean' not in record
    assert record['omega_pairs'] == 60_000 * 59_999 // 2
    assert record['omega_estimate_gib'] > record['omega_budget_gib']
    assert 'degenerate' in record['stability_skipped']


@pytest.mark.usefixtures('sampling_only')
def test_a_skipped_omega_is_estimated_rather_than_abandoned() -> None:
    """Where the exact Omega is unaffordable, it is estimated from sampled node pairs.

    Both of Omega's terms are statistics over node pairs, so drawing pairs estimates it at a cost
    that does not depend on community size.
    """
    huge = {0: list(range(60_000))}
    other = {0: list(range(59_000)), 1: list(range(59_000, 60_000))}
    record = stability_or_reason([huge, other], omega_samples=20_000)

    assert 'omega_mean' not in record, 'the exact index must still be reported as skipped'
    assert 'stability_skipped' in record
    assert -1.0 <= record['omega_sampled_mean'] <= 1.0
    assert record['omega_sampled_low'] <= record['omega_sampled_mean'] <= record['omega_sampled_high']
    # recorded so that the estimate can be recomputed from its row
    assert record['omega_samples'] == 20_000
    assert 'omega_sample_seed' in record


def test_an_affordable_cover_is_never_estimated() -> None:
    small = {0: list(range(50)), 1: list(range(50, 100))}
    other = {0: list(range(40)), 1: list(range(40, 100))}
    record = stability_or_reason([small, other])

    assert 'omega_mean' in record
    assert not any(key.startswith('omega_sampled') for key in record)


@pytest.mark.usefixtures('sampling_only')
def test_a_skipped_omega_still_reports_nmi_max() -> None:
    """Only Omega is unaffordable on a degenerate cover, so only Omega is skipped.

    NMI_max is quadratic in the number of communities, not in their sizes, so it costs
    seconds on the covers that would need hundreds of GiB of Omega.
    """
    huge = {0: list(range(60_000))}
    other = {0: list(range(59_000)), 1: list(range(59_000, 60_000))}
    record = stability_or_reason([huge, other])

    assert 'stability_skipped' in record
    assert 'omega_mean' not in record
    assert 'onmi_max_mean' in record
    assert 0.0 <= record['onmi_max_mean'] <= 1.0


def test_an_ordinary_cover_is_still_measured() -> None:
    cover = {i: [f'n{j}' for j in range(i * 10, i * 10 + 10)] for i in range(20)}
    record = stability_or_reason([cover, cover])

    assert record['omega_mean'] == pytest.approx(1.0)
    assert 'stability_skipped' not in record


@pytest.mark.usefixtures('sampling_only')
def test_the_budget_is_a_parameter_not_a_constant() -> None:
    cover = {i: [f'n{j}' for j in range(i * 10, i * 10 + 10)] for i in range(20)}

    assert 'stability_skipped' in stability_or_reason([cover, cover], budget_gib=0.0)


@pytest.mark.usefixtures('sampling_only')
def test_a_sampled_pair_is_scored_over_every_covers_nodes() -> None:
    """The sampled path scores each pair over the nodes any cover places, as the enumeration and the moments do."""
    a = {0: list(range(30)), 1: list(range(30, 60))}
    b = {0: list(range(25)), 1: list(range(25, 60))}
    # the third cover places ten nodes the first two do not
    c = {0: list(range(30)), 1: list(range(30, 70))}
    record = stability_or_reason([a, b, c], budget_gib=0.0, omega_samples=5_000)

    nodes = sorted(range(70), key=repr)
    expected = omega_index_sampled(a, b, nodes=nodes, samples=5_000, seed=OMEGA_SAMPLE_SEED).omega
    pair = next(p for p in record['agreement_pairs'] if p['seeds'] == [0, 1])
    assert pair['omega_sampled'] == pytest.approx(expected)


def test_hub_placement_records_the_community_labels_beside_the_sizes(star: nx.DiGraph) -> None:
    report = hub_placement(star, {'small': ['hub', 'n1'], 'big': ['hub', 'n2', 'n3', 'n4']})
    row = report['hubs'][0]

    assert row['community_sizes'] == [4, 2]
    assert row['community_ids'] == ['big', 'small']


def test_hub_placement_truncates_ids_and_sizes_together(star: nx.DiGraph) -> None:
    """Both lists are capped at five, and stay aligned, each size beside its own label."""
    cover = {f'c{i}': ['hub', *[f'n{j}' for j in range(1, i + 2)]] for i in range(7)}
    row = hub_placement(star, cover)['hubs'][0]

    assert row['n_memberships'] == 7
    assert len(row['community_sizes']) == len(row['community_ids']) == 5
    assert row['community_ids'] == ['c6', 'c5', 'c4', 'c3', 'c2']


# --- Q_dwo and kept covers ------------------------------------------------------------------


@pytest.fixture
def two_cliques() -> nx.DiGraph:
    """Return two directed, weighted 5-cliques joined by one reciprocal edge, with integer node ids."""
    graph = nx.DiGraph()
    for block in (range(5), range(5, 10)):
        for u in block:
            for v in block:
                if u != v:
                    graph.add_edge(u, v, weight=1 + (u + v) % 3)
    graph.add_edge(4, 5, weight=1)
    graph.add_edge(5, 4, weight=1)
    return graph


def test_a_kept_cover_round_trips_with_node_types_intact(tmp_path: Path) -> None:
    """Integer ids come back as integers, not as the strings JSON stores."""
    cover = {7: [1, 2, 3], 'x': ['a', 4]}
    path = save_cover(tmp_path, cover, graph='g', method='oslom', arm='weighted', threshold=0.1, seed=42)

    assert path.name == cover_filename('g', 'oslom', 'weighted', 0.1, 42)
    assert sorted(load_cover(path).values(), key=len) == [['a', 4], [1, 2, 3]]


def test_a_kept_cover_carries_what_produced_it(tmp_path: Path) -> None:
    """A cover file records its method, configuration, seed, and options, independently of its directory."""
    path = save_cover(tmp_path, {0: [1]}, graph='g', method='slpa', arm='unweighted',
                      threshold=0.15, seed=43, options={'internal_only': True})
    meta = json.loads(path.read_text())

    assert (meta['method'], meta['arm'], meta['seed'], meta['options']) == (
        'slpa', 'unweighted', 43, {'internal_only': True})


def test_run_arm_keeps_one_cover_per_seed(two_cliques: nx.DiGraph, tmp_path: Path) -> None:
    """Every seed's cover is kept, not only the first seed's."""
    row = run_arm(two_cliques, 'g', 'slpa', 0.15, weighted=True, seeds=(1, 2, 3),
                  keep_covers=tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        cover_filename('g', 'slpa', 'weighted', 0.15, seed) for seed in (1, 2, 3)]
    assert row['covers_dir'] == str(tmp_path)


def test_run_arm_keeps_nothing_unless_asked(two_cliques: nx.DiGraph) -> None:
    assert 'covers_dir' not in run_arm(two_cliques, 'g', 'slpa', 0.15, weighted=True, seeds=(1,))


def test_q_dwo_is_scored_on_the_weighted_graph_for_both_arms(
    two_cliques: nx.DiGraph, tmp_path: Path,
) -> None:
    """The unweighted configuration's graph has no weights, so its weighted Q_dwo is scored on the weighted graph."""
    stripped = strip_weights(two_cliques)
    row = run_arm(stripped, 'g', 'slpa', 0.15, weighted=False, seeds=(1,),
                  score_graph=two_cliques, keep_covers=tmp_path)
    cover = load_cover(next(tmp_path.iterdir()))

    assert row['dwo_modularity_w'] == modularity_dwo(two_cliques, cover, weight='weight'), 'unrounded'
    assert row['dwo_modularity'] == modularity_dwo(stripped, cover, weight=None)


def test_weighted_q_dwo_is_absent_without_a_graph_to_score_it_on(two_cliques: nx.DiGraph) -> None:
    """Without `score_graph` there is no weighted column, and no fallback to the configuration's own graph."""
    row = run_arm(two_cliques, 'g', 'slpa', 0.15, weighted=True, seeds=(1,))

    assert 'dwo_modularity' in row
    assert 'dwo_modularity_w' not in row


# --- every seed's quality, and OSLOM's depth ----------------------------------------


def test_every_seed_is_scored_not_only_the_first(two_cliques: nx.DiGraph, tmp_path: Path) -> None:
    """The first seed's columns are kept, and each seed's own quality is recorded beside them."""
    row = run_arm(strip_weights(two_cliques), 'g', 'slpa', 0.15, weighted=False, seeds=(1, 2, 3),
                  score_graph=two_cliques, keep_covers=tmp_path)
    covers = [load_cover(tmp_path / cover_filename('g', 'slpa', 'unweighted', 0.15, seed))
              for seed in (1, 2, 3)]
    stripped = strip_weights(two_cliques)

    assert [q['seed'] for q in row['per_seed_quality']] == [1, 2, 3]
    for quality, cover in zip(row['per_seed_quality'], covers, strict=True):
        assert quality == {'seed': quality['seed'], **seed_quality(stripped, cover, two_cliques)}
    expected = [modularity_ov(stripped, cover) for cover in covers]
    assert row['ov_modularity_mean'] == pytest.approx(sum(expected) / 3)
    assert row['ov_modularity'] == expected[0], 'the first seed, unrounded'
    assert {'dq_modularity_std', 'lq_modularity_mean', 'dwo_modularity_mean',
            'dwo_modularity_w_mean'} <= set(row)


def test_weighted_q_dwo_per_seed_needs_a_graph_to_score_it_on(two_cliques: nx.DiGraph) -> None:
    row = run_arm(two_cliques, 'g', 'slpa', 0.15, weighted=True, seeds=(1, 2))

    assert 'dwo_modularity_w_mean' not in row
    assert all('dwo_modularity_w' not in q for q in row['per_seed_quality'])


def test_oslom_depth_moves_together_unless_set_apart() -> None:
    assert oslom_depth(None) == {}
    assert oslom_depth(3) == {'runs': 3, 'higher_runs': 3}
    assert oslom_depth(20, 50) == {'runs': 20, 'higher_runs': 50}
    with pytest.raises(ValueError, match='needs oslom_runs'):
        oslom_depth(None, 50)


def test_the_depth_reaches_oslom_and_the_row(
    two_cliques: nx.DiGraph, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 10/50 run under a preset that lowers the depth reaches the binary as 10/50."""
    from coverchecks import diagnostics  # noqa: PLC0415

    seen = []

    def fake_oslom(_graph: nx.DiGraph, **kwargs: object) -> dict[int, list[int]]:
        seen.append(kwargs)
        return {0: list(range(5)), 1: list(range(5, 10))}

    monkeypatch.setattr(diagnostics, 'oslom', fake_oslom)
    row = run_arm(two_cliques, 'g', 'oslom', 0.1, weighted=False, seeds=(1, 2),
                  oslom_runs=10, oslom_higher_runs=50, keep_covers=tmp_path)

    assert [(k['runs'], k['higher_runs']) for k in seen] == [(10, 50), (10, 50)]
    assert (row['oslom_runs'], row['oslom_higher_runs']) == (10, 50)
    meta = json.loads(next(tmp_path.iterdir()).read_text())
    assert (meta['oslom_runs'], meta['oslom_higher_runs']) == (10, 50)
    assert 'oslom_higher_runs' not in run_arm(two_cliques, 'g', 'oslom', 0.1, weighted=False,
                                              seeds=(1,), oslom_runs=3)


# --- merging a re-run's new fields -----------------------------------------------------------------

_MERGE_SPEC = importlib.util.spec_from_file_location(
    'merge_diagnostic_fields', Path(__file__).parent.parent / 'scripts' / 'merge_diagnostic_fields.py')
assert _MERGE_SPEC is not None
assert _MERGE_SPEC.loader is not None
merge = importlib.util.module_from_spec(_MERGE_SPEC)
_MERGE_SPEC.loader.exec_module(merge)


def _row(**changes: object) -> dict:
    base = {'graph': 'enron', 'arm': 'unweighted', 'method': 'oslom', 'threshold': 0.1,
            'k': 287.0, 'omega_mean': 0.42933, 'hubs': [{'node': 'a', 'community_ids': [3]}],
            'seconds_per_seed': 100.0}
    return {**base, **changes}


def test_a_reproduced_arm_gets_the_new_fields() -> None:
    """A re-run identical in every shared field but timing describes the same cover, so its new fields are merged."""
    recorded = _row()
    verdict, _ = merge.merge_one(recorded, _row(dwo_modularity=0.5, seconds_per_seed=90.0),
                                 ('dwo_modularity',), Path('rerun.json'))

    assert verdict == 2
    assert recorded['dwo_modularity'] == 0.5
    assert 'rerun.json' in recorded['fields_source']


def test_an_arm_that_moved_is_refused_and_left_untouched() -> None:
    """A re-run whose `k` moved (287.0 against 285.333) describes another cover, so its Q_dwo is refused."""
    recorded = _row()
    verdict, note = merge.merge_one(recorded, _row(k=285.333, dwo_modularity=0.5),
                                    ('dwo_modularity',), Path('rerun.json'))

    assert verdict == 1
    assert 'k' in note
    assert 'dwo_modularity' not in recorded


def test_a_moved_hub_label_blocks_the_merge() -> None:
    """A hub with a different community label makes a different cover."""
    verdict, _ = merge.merge_one(_row(), _row(hubs=[{'node': 'a', 'community_ids': [4]}],
                                              dwo_modularity=0.5),
                                 ('dwo_modularity',), Path('rerun.json'))

    assert verdict == 1


def test_fields_the_recorded_row_predates_do_not_block_the_merge() -> None:
    """Fields present in the re-run but absent from the recorded row do not count as a difference."""
    verdict, _ = merge.merge_one(_row(), _row(dwo_modularity=0.5, permuted_weights_seed=None),
                                 ('dwo_modularity',), Path('rerun.json'))

    assert verdict == 2


def test_a_recorded_value_is_never_overwritten_with_a_different_one() -> None:
    """A clash is refused rather than resolved in the re-run's favour."""
    verdict, _ = merge.merge_one(_row(dwo_modularity=0.4), _row(dwo_modularity=0.5),
                                 ('dwo_modularity',), Path('rerun.json'))

    assert verdict == 1
