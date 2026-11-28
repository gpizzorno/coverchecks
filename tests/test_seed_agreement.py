"""Tests for pairwise stability over seed pairs and its seed-level uncertainty."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from coverchecks.diagnostics import stability_or_reason
from coverchecks.metrics.covers import comms_dict_to_nodes
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi
from coverchecks.metrics.stability import pairwise_agreements, pairwise_stability, seed_agreement_interval
from coverchecks.scoring import _stability_summary


def _covers() -> list[dict[int, list[int]]]:
    """Return four covers of 40 nodes that disagree by different amounts."""
    base = {0: list(range(20)), 1: list(range(20, 40))}
    shifted = {0: list(range(18)), 1: list(range(18, 40))}
    split = {0: list(range(10)), 1: list(range(10, 20)), 2: list(range(20, 40))}
    overlapping = {0: list(range(22)), 1: list(range(18, 40))}
    return [base, shifted, split, overlapping]


# ---------------------------------------------------------------------------
# every pair is available, and the summary agrees with the pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('metric', ['omega', 'onmi', 'onmi_max'])
def test_every_pair_is_returned_and_matches_the_index(metric: str) -> None:
    covers = _covers()
    pairs = pairwise_agreements(covers, metric)

    assert [(i, j) for i, j, _ in pairs] == [(i, j) for i in range(4) for j in range(i + 1, 4)]
    nodes = sorted({n for c in covers for m in c.values() for n in m})
    for i, j, value in pairs:
        if metric == 'omega':
            expected = omega_index(covers[i], covers[j], nodes=nodes)
        else:
            expected = overlapping_nmi(covers[i], covers[j],
                                       variant='lfk' if metric == 'onmi' else 'max')
        assert value == pytest.approx(expected)


@pytest.mark.parametrize('metric', ['omega', 'onmi_max'])
def test_the_old_minimum_and_mean_are_unchanged(metric: str) -> None:
    """The minimum and mean of `pairwise_stability` agree with the pairs."""
    covers = _covers()
    values = [v for _, _, v in pairwise_agreements(covers, metric)]

    low, mean = pairwise_stability(covers, metric)

    assert low == pytest.approx(min(values))
    assert mean == pytest.approx(float(np.mean(values)))


def test_a_single_run_still_agrees_with_itself_and_an_unknown_metric_still_fails() -> None:
    assert pairwise_stability([_covers()[0]], 'omega') == (1.0, 1.0)
    with pytest.raises(ValueError, match='metric must be one of'):
        pairwise_stability([_covers()[0]], 'nonsense')


# ---------------------------------------------------------------------------
# the interval resamples seeds, since the pairs are not independent
# ---------------------------------------------------------------------------


def test_identical_runs_have_no_uncertainty() -> None:
    pairs = [(i, j, 1.0) for i in range(5) for j in range(i + 1, 5)]
    summary = seed_agreement_interval(pairs, 5)

    assert summary.mean == summary.minimum == summary.maximum == 1.0
    assert summary.jackknife_se == pytest.approx(0.0)
    assert summary.low == summary.high == 1.0


def test_the_jackknife_leaves_out_seeds_not_pairs() -> None:
    """Checked by hand on a three-seed table, where leaving out a seed leaves one pair."""
    pairs = [(0, 1, 0.9), (0, 2, 0.5), (1, 2, 0.7)]
    summary = seed_agreement_interval(pairs, 3)

    leave_out = np.array([0.7, 0.5, 0.9])  # drop seed 0 -> pair (1,2), and so on
    expected = math.sqrt(2 / 3 * np.sum((leave_out - leave_out.mean()) ** 2))
    assert summary.jackknife_se == pytest.approx(expected)
    assert summary.mean == pytest.approx(0.7)


def test_the_interval_brackets_the_mean_and_is_reproducible() -> None:
    rng = np.random.default_rng(3)
    pairs = [(i, j, float(rng.uniform(0.3, 0.7))) for i in range(8) for j in range(i + 1, 8)]

    first = seed_agreement_interval(pairs, 8, seed=11)
    again = seed_agreement_interval(pairs, 8, seed=11)

    assert first == again
    assert first.low is not None
    assert first.high is not None
    assert first.low <= first.mean <= first.high
    assert first.minimum <= first.low
    assert first.high <= first.maximum


def test_one_seed_that_disagrees_with_the_rest_widens_the_interval() -> None:
    """One seed that disagrees with the rest lowers n - 1 pairs at once."""
    calm = [(i, j, 0.8) for i in range(6) for j in range(i + 1, 6)]
    rogue = [(i, j, 0.2 if 0 in (i, j) else 0.8) for i in range(6) for j in range(i + 1, 6)]

    assert seed_agreement_interval(rogue, 6).jackknife_se > seed_agreement_interval(calm, 6).jackknife_se  # ty: ignore[unsupported-operator]
    rogue_summary = seed_agreement_interval(rogue, 6)
    assert rogue_summary.high is not None
    assert rogue_summary.low is not None
    assert rogue_summary.high - rogue_summary.low > 0.1


def test_below_three_seeds_only_the_point_figures_are_defined() -> None:
    summary = seed_agreement_interval([(0, 1, 0.6)], 2)

    assert (summary.mean, summary.minimum, summary.maximum) == (0.6, 0.6, 0.6)
    assert summary.jackknife_se is None
    assert summary.low is None
    assert summary.high is None


def test_a_pair_outside_the_seed_range_is_refused() -> None:
    with pytest.raises(ValueError, match='outside'):
        seed_agreement_interval([(0, 3, 0.5)], 3)
    with pytest.raises(ValueError, match='no pairs'):
        seed_agreement_interval([], 3)


# ---------------------------------------------------------------------------
# where the figures are written
# ---------------------------------------------------------------------------


def test_the_sweep_summary_adds_columns_without_changing_the_old_ones() -> None:
    covers = _covers()
    summary = _stability_summary([comms_dict_to_nodes(c) for c in covers], ('omega', 'onmi_max'))

    for name in ('omega', 'onmi_max'):
        low, mean = pairwise_stability(covers, name)
        assert summary[f'{name}_mean'] == pytest.approx(mean)
        assert summary[f'{name}_min'] == pytest.approx(low)
        assert summary[f'{name}_boot_low'] <= summary[f'{name}_mean'] <= summary[f'{name}_boot_high']
        assert summary[f'{name}_se'] >= 0.0
        assert summary[f'{name}_max'] >= summary[f'{name}_mean']


def test_the_diagnostics_record_keeps_every_pair_with_its_seeds() -> None:
    covers = _covers()
    record = stability_or_reason(covers, seeds=(42, 43, 44, 45))

    assert len(record['agreement_pairs']) == 6
    assert record['agreement_pairs'][0]['seeds'] == [42, 43]
    values = [p['omega'] for p in record['agreement_pairs']]
    assert record['omega_mean'] == pytest.approx(float(np.mean(values)))
    assert record['omega_min'] == pytest.approx(min(values))
    assert record['omega_boot_low'] <= record['omega_mean'] <= record['omega_boot_high']
    assert all('onmi_max' in p for p in record['agreement_pairs'])


@pytest.mark.usefixtures('sampling_only')
def test_the_sampled_path_keeps_the_meaning_of_its_old_keys() -> None:
    """`omega_sampled_low` and `_high` bound one pair's sampling error, and the seed bootstrap is under `_boot_low`."""
    huge = {0: list(range(60_000))}
    near = {0: list(range(59_000)), 1: list(range(59_000, 60_000))}
    other = {0: list(range(58_000)), 1: list(range(58_000, 60_000))}
    record = stability_or_reason([huge, near, other], omega_samples=20_000, seeds=(1, 2, 3))

    assert 'omega_mean' not in record
    assert record['omega_sampled_low'] <= record['omega_sampled_mean'] <= record['omega_sampled_high']
    assert record['omega_sampled_boot_low'] <= record['omega_sampled_mean']
    assert [p['seeds'] for p in record['agreement_pairs']] == [[1, 2], [1, 3], [2, 3]]
    assert all('omega_sampled' in p for p in record['agreement_pairs'])


def test_seeds_must_match_the_covers() -> None:
    with pytest.raises(ValueError, match='seeds for'):
        stability_or_reason(_covers(), seeds=(1, 2))


# ---------------------------------------------------------------------------
# the hub-handling script
# ---------------------------------------------------------------------------

_SPEC = importlib.util.spec_from_file_location(
    'eval_hub_conditioning',
    Path(__file__).parent.parent / 'scripts' / 'eval_hub_conditioning.py')
assert _SPEC is not None
assert _SPEC.loader is not None
hub_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hub_script)


def test_a_hub_arm_records_every_seed_and_every_pair(monkeypatch, tmp_path) -> None:
    graph = nx.DiGraph()
    graph.add_edges_from((i, j) for i in range(8) for j in range(8) if i != j)
    graph.add_edges_from((i, j) for i in range(8, 16) for j in range(8, 16) if i != j)
    graph.add_edges_from([(7, 8), (8, 7)])

    def fake_oslom(graph, **kwargs):  # noqa: ARG001
        # one node moves with the seed, so the seeds disagree a little
        moved = kwargs['seed'] % 3
        first = [n for n in range(8) if n != moved]
        return {0: first, 1: [*range(8, 16), moved]}

    monkeypatch.setattr(hub_script, 'oslom', fake_oslom)
    row = hub_script._arm(graph, 'full graph (baseline)', 7, seeds=(42, 43, 44, 45),  # noqa: SLF001
                          keep_covers=tmp_path, dataset='toy')

    assert [r['seed'] for r in row['per_seed']] == [42, 43, 44, 45]
    assert all('ov_modularity' in r for r in row['per_seed'])
    assert len(row['agreement_pairs']) == 6
    assert row['stability_omega_boot_low'] <= row['stability_omega'] + 1e-3
    assert row['stability_omega_se'] is not None
    assert len(list(tmp_path.glob('toy_oslom_full-graph--baseline*_s*.json'))) == 4
