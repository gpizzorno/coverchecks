"""Tests for accuracy scoring against a reference cover, and for the cover-shape diagnostics."""

from __future__ import annotations

import random
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.datasets import EMAIL_EU_LABELS, load_ground_truth
from coverchecks.scoring import _score_against_reference, score_parameter_set


@pytest.fixture
def reference() -> dict[int, list[int]]:
    """Return a partition of 48 nodes into six communities of eight."""
    return {c: list(range(c * 8, c * 8 + 8)) for c in range(6)}


@pytest.fixture
def universe() -> list[int]:
    return list(range(48))


# ---------------------------------------------------------------------------
# the scorer
# ---------------------------------------------------------------------------


def test_identical_cover_scores_one(reference: dict, universe: list) -> None:
    scored = _score_against_reference(reference, reference, universe)
    for name in ('f1', 'omega', 'onmi'):
        assert scored[name] == pytest.approx(1.0), f'{name} was {scored[name]}'
    assert scored['omega_sampled'] is False


def test_random_cover_scores_near_zero(reference: dict, universe: list) -> None:
    rng = random.Random(0)
    shuffled = {c: rng.sample(universe, 8) for c in range(6)}
    scored = _score_against_reference(shuffled, reference, universe)

    assert scored['omega'] < 0.1
    assert scored['onmi'] < 0.1


def test_one_community_of_everything_scores_zero_not_half(reference: dict, universe: list) -> None:
    """NMI_max scores one community of every node zero against the reference cover, but LFK does not reach zero."""
    from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi  # noqa: PLC0415

    everything = {0: list(universe)}

    lfk = overlapping_nmi(everything, reference, variant='lfk', nodes=universe)
    scored = _score_against_reference(everything, reference, universe)

    assert scored['onmi'] == pytest.approx(0.0, abs=1e-9), 'NMI_max must reject the degenerate cover'
    assert lfk > scored['onmi'], 'fixture no longer reproduces the LFK floor problem'


def test_dropped_nodes_are_not_excused(reference: dict, universe: list) -> None:
    """Scoring uses the full node universe, not its intersection with the detected cover.

    A node that size filtering dropped from the detected cover counts against it.
    """
    partial = {c: members for c, members in reference.items() if c < 3}

    honest = _score_against_reference(partial, reference, universe)
    kept = {n for v in partial.values() for n in v}
    restricted = {c: [n for n in members if n in kept] for c, members in reference.items()}
    flattering = _score_against_reference(partial, {c: m for c, m in restricted.items() if m}, sorted(kept))

    assert honest['omega'] < flattering['omega'], 'the full universe must penalize dropped nodes'
    # a universe narrower than the reference cover is refused
    with pytest.raises(ValueError, match='not in the node universe'):
        _score_against_reference(partial, reference, sorted(kept))


# ---------------------------------------------------------------------------
# wiring through `score_parameter_set`
# ---------------------------------------------------------------------------


@pytest.fixture
def graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for block in range(3):
        base = block * 12
        for i in range(12):
            for j in range(12):
                if i != j and (i + j) % 3 == 0:
                    g.add_edge(base + i, base + j)
    g.add_edge(1, 13)
    g.add_edge(13, 25)
    return g


PARAMS = {'graph_label': 'toy', 'threshold': 0.3, 'max_iterations': 10,
          'min_community_size': 3, 'max_community_size': 30, 'target_size_range': (5, 20)}

GT_KEYS = ('gt_f1_mean', 'gt_omega_mean', 'gt_onmi_mean', 'gt_f1_max', 'gt_omega_max', 'gt_onmi_max')


def test_accuracy_columns_absent_without_ground_truth(graph: nx.DiGraph) -> None:
    result = score_parameter_set(graph, PARAMS, n_seeds=2, stability_metrics=[])
    assert not [k for k in result if k.startswith('gt_')]


def test_accuracy_columns_present_with_ground_truth(graph: nx.DiGraph) -> None:
    truth = {c: list(range(c * 12, c * 12 + 12)) for c in range(3)}
    result = score_parameter_set(graph, PARAMS, n_seeds=2, stability_metrics=[], ground_truth=truth)

    for key in GT_KEYS:
        assert key in result, f'{key} missing'
        assert 0.0 <= result[key] <= 1.0


def test_accuracy_and_stability_are_distinct_measurements(graph: nx.DiGraph) -> None:
    """`omega_mean` is the stability between seeds, and `gt_omega_mean` the accuracy against the reference cover."""
    truth = {c: list(range(c * 12, c * 12 + 12)) for c in range(3)}
    result = score_parameter_set(graph, PARAMS, n_seeds=3, stability_metrics=['omega'], ground_truth=truth)

    assert 'omega_mean' in result
    assert 'gt_omega_mean' in result
    assert result['omega_mean'] != result['gt_omega_mean']


# ---------------------------------------------------------------------------
# the degenerate-cover guard
# ---------------------------------------------------------------------------


@pytest.fixture
def tight_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every cover too expensive for the exact index, and the draw small enough for a test."""
    from coverchecks import scoring  # noqa: PLC0415

    monkeypatch.setattr(scoring, 'OMEGA_BUDGET_GIB', 0.0)
    monkeypatch.setattr(scoring, 'OMEGA_SAMPLES', 50_000)


@pytest.mark.usefixtures('tight_budget')
@pytest.mark.usefixtures('sampling_only')
def test_accuracy_over_budget_is_sampled_and_says_so(reference: dict, universe: list) -> None:
    """Over the budget, accuracy is sampled, flagged, and within 0.02 of the exact Omega."""
    from coverchecks.metrics.omega_index import omega_index  # noqa: PLC0415

    rng = random.Random(1)
    detected = {c: rng.sample(universe, 12) for c in range(6)}
    scored = _score_against_reference(detected, reference, universe)

    assert scored['omega_sampled'] is True
    assert scored['omega'] == pytest.approx(omega_index(detected, reference, nodes=universe), abs=0.02)


def test_accuracy_within_budget_stays_exact(reference: dict, universe: list) -> None:
    from coverchecks.metrics.omega_index import omega_index  # noqa: PLC0415

    everything = {0: list(universe)}
    scored = _score_against_reference(everything, reference, universe)

    assert scored['omega_sampled'] is False
    assert scored['omega'] == omega_index(everything, reference, nodes=universe)


@pytest.mark.usefixtures('tight_budget')
@pytest.mark.usefixtures('sampling_only')
def test_sampled_stability_keeps_the_exact_columns_and_flags_the_row() -> None:
    """The estimate goes under `omega_*`, since a selector reads `omega_mean` at every setting."""
    from coverchecks.metrics.covers import comms_dict_to_nodes  # noqa: PLC0415
    from coverchecks.scoring import stability_summary  # noqa: PLC0415

    rng = random.Random(2)
    covers = [comms_dict_to_nodes({c: rng.sample(range(48), 16) for c in range(4)}) for _ in range(3)]
    sampled = stability_summary(covers, ['omega', 'onmi_max'])

    assert sampled['omega_sampled'] is True
    assert sampled['omega_budget_gib'] == 0.0
    assert {'omega_mean', 'omega_min', 'omega_max', 'onmi_max_mean'} <= sampled.keys()


def test_stability_within_budget_is_unchanged(graph: nx.DiGraph) -> None:
    result = score_parameter_set(graph, PARAMS, n_seeds=3, stability_metrics=['omega'])

    assert 'omega_mean' in result
    assert 'omega_sampled' not in result, 'a sweep below the budget must keep its columns'


@pytest.mark.usefixtures('tight_budget')
@pytest.mark.usefixtures('sampling_only')
def test_a_sampled_seed_is_counted_on_the_row(graph: nx.DiGraph) -> None:
    """A sampled seed still enters `gt_omega_mean`, so no setting is missing from the median protocol."""
    truth = {c: list(range(c * 12, c * 12 + 12)) for c in range(3)}
    result = score_parameter_set(graph, PARAMS, n_seeds=2, stability_metrics=[], ground_truth=truth)

    assert result['gt_omega_sampled_seeds'] == 2
    assert 0.0 <= result['gt_omega_mean'] <= 1.0


def test_no_sampling_columns_below_the_budget(graph: nx.DiGraph) -> None:
    truth = {c: list(range(c * 12, c * 12 + 12)) for c in range(3)}
    result = score_parameter_set(graph, PARAMS, n_seeds=2, stability_metrics=[], ground_truth=truth)

    assert 'gt_omega_sampled_seeds' not in result


# ---------------------------------------------------------------------------
# the loader
# ---------------------------------------------------------------------------


def test_datasets_without_ground_truth_return_none() -> None:
    """Advogato and both Enron graphs have no reference cover, and the loader returns `None` for them, never raising."""
    for name in ('advogato', 'enron', 'email-enron-snap'):
        assert load_ground_truth(name, 'data') is None, name


@pytest.mark.network
@pytest.mark.skipif(not (Path('data') / 'email-eu-core').exists(), reason='email-Eu-core is not downloaded here')
def test_email_eu_core_departments_are_restricted_to_the_graph() -> None:
    """SNAP labels 1,005 nodes and the edge list holds 986, and the reference cover keeps only the 986.

    `omega_index` would silently drop the other 19, so a reference cover that kept them would be scored on another
    node set.
    """
    from coverchecks.datasets import load_dataset  # noqa: PLC0415

    truth = load_ground_truth('email-eu-core', 'data')
    assert truth is not None
    members = {node for community in truth.values() for node in community}

    assert len(truth) == 42
    assert members == set(load_dataset('email-eu-core', 'data').nodes())
    assert all(community for community in truth.values())


def test_the_email_eu_core_reference_cover_keeps_only_the_nodes_of_the_edge_list(tmp_path: Path) -> None:
    """A node with no arc but a loop is not in the graph, and a department left with no member is dropped."""
    folder = tmp_path / 'email-eu-core'
    folder.mkdir()
    (folder / 'email-Eu-core.txt').write_text('# a comment\n0 1\n1 2\n2 0\n3 3\n')
    (folder / EMAIL_EU_LABELS).write_text('0 5\n1 5\n2 7\n3 7\n4 9\n')
    assert load_ground_truth('email-eu-core', tmp_path) == {5: [0, 1], 7: [2]}
    (folder / EMAIL_EU_LABELS).unlink()
    with pytest.raises(FileNotFoundError, match='no reference cover'):
        load_ground_truth('email-eu-core', tmp_path)
    with pytest.raises(FileNotFoundError, match=r'email-Eu-core-department-labels; do curl -L'):
        load_ground_truth('email-eu-core', tmp_path)


def test_missing_subsample_raises_with_a_build_hint(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match=r'build_wikitopcats\.py --data-dir .* --n 5 --extend 20'):
        load_ground_truth('wikitopcats:nonexistent', tmp_path)


# ---------------------------------------------------------------------------
# cover-shape diagnostics
# ---------------------------------------------------------------------------


def test_cover_shape_measures_overlap_and_size() -> None:
    from coverchecks.metrics.cluster_stats import cover_shape  # noqa: PLC0415

    # three communities of four, with node 0 in two of them
    cover = {0: [0, 1, 2, 3], 1: [0, 4, 5, 6], 2: [7, 8, 9, 10]}
    shape = cover_shape(cover)

    assert shape['n_communities'] == 3
    assert shape['avg_size'] == 4
    assert shape['memberships_per_node'] == pytest.approx(12 / 11)
    assert shape['overlap_pct'] == pytest.approx(100 / 11)


def test_cover_shape_prefixes_keys() -> None:
    from coverchecks.metrics.cluster_stats import cover_shape  # noqa: PLC0415

    assert set(cover_shape({0: [1, 2]}, 'gt')) == {
        'gt_n_communities', 'gt_avg_size', 'gt_memberships_per_node', 'gt_overlap_pct',
    }


def test_cover_shape_handles_an_empty_cover() -> None:
    from coverchecks.metrics.cluster_stats import cover_shape  # noqa: PLC0415

    assert cover_shape({})['n_communities'] == 0


def test_slpa_reports_the_cover_before_size_filtering(graph: nx.DiGraph) -> None:
    """The size-shaping stage can remove much of the overlap propagation finds, so the cover before it is recorded."""
    from coverchecks.methods.slpa import slpa  # noqa: PLC0415

    diagnostics: dict[str, float] = {}
    slpa(graph, threshold=0.1, max_iterations=10, min_community_size=3,
         max_community_size=30, target_size_range=(5, 20), random_seed=42,
         diagnostics=diagnostics)

    assert diagnostics['pre_filter_n_communities'] > 0
    assert 'pre_filter_overlap_pct' in diagnostics
    assert diagnostics['iterations_run'] > 0


def test_shape_ratios_flag_a_mismatched_grid(graph: nx.DiGraph) -> None:
    """A size ratio near 1.0 marks a grid aimed at the reference cover's sizes, and here it falls below 0.6.

    The reference cover has three communities of 12, and the size constraints allow at most four members.
    """
    truth = {c: list(range(c * 12, c * 12 + 12)) for c in range(3)}
    result = score_parameter_set(
        graph,
        {**PARAMS, 'min_community_size': 2, 'max_community_size': 4, 'target_size_range': (2, 4)},
        n_seeds=1, stability_metrics=[], ground_truth=truth,
    )

    assert result['gt_avg_size'] == pytest.approx(12.0)
    assert result['size_ratio_detected_over_gt'] < 0.6
    assert 'overlap_ratio_detected_over_gt' in result or result['gt_overlap_pct'] == 0


def test_shape_columns_absent_without_ground_truth(graph: nx.DiGraph) -> None:
    """The detected shape is always recorded, and the reference cover's shape and the ratios only beside a reference."""
    result = score_parameter_set(graph, PARAMS, n_seeds=1, stability_metrics=[])

    assert 'detected_overlap_pct' in result
    assert 'pre_filter_overlap_pct' in result
    assert 'gt_overlap_pct' not in result
    assert 'size_ratio_detected_over_gt' not in result
