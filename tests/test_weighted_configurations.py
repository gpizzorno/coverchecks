"""Tests of the weighted and unweighted configurations, WERW-Kpath pre-weighting, and the permutation controls."""

from __future__ import annotations

import json
from pathlib import Path

from coverchecks.report import sources


def test_the_weight_arms_are_paired_and_complete() -> None:
    arms = sources.weight_arms()
    unweighted = {a.stem for a in arms if a.arm == 'unweighted'}
    weighted = {a.stem for a in arms if a.arm == 'weighted'}

    assert unweighted == weighted
    assert len(sources.weight_arm_deltas()) == len(unweighted)


def test_dropping_the_weights_helps_more_where_there_is_more_overlap() -> None:
    """The weighted null suppresses overlap, so the cost of the weights grows with planted overlap."""
    deltas = sources.weight_arm_deltas()
    none = [d.gt_omega for d in deltas if d.planted_overlap == 0]
    most = [d.gt_omega for d in deltas if d.planted_overlap == max(x.planted_overlap for x in deltas)]

    assert sum(most) / len(most) > sum(none) / len(none)


def test_both_arms_under_detect_overlap() -> None:
    arms = [a for a in sources.weight_arms() if a.planted_overlap > 0]

    assert arms
    assert all(a.overlap_pct < a.planted_overlap for a in arms)


def _configuration() -> dict:
    return {
        'werw_arms': [
            {'arm': 'reinforced/both/k20/degree', 'pairs': 540, 'mean_delta': -0.065,
             'median_delta': -0.022, 'wins': 0, 'losses': 394, 'mean_delta_hard': -0.097},
            {'arm': 'uniform/both/k20/degree', 'pairs': 540, 'mean_delta': -0.068,
             'median_delta': -0.024, 'wins': 6, 'losses': 380, 'mean_delta_hard': -0.102},
        ],
        'werw_reference': 'reinforced/both/k20/degree',
        # the first realization's spreads and the ten-realization ones
        **{key: {
            'unweighted suite': [
                {'axis': 'threshold', 'levels': 3, 'low': 0.56, 'high': 0.58, 'spread': 0.011},
            ],
            'weighted suite, weighted': [
                {'axis': 'coverage', 'levels': 3, 'low': 0.74, 'high': 0.76, 'spread': 0.017},
            ],
        } for key in ('inertness', 'inertness_replicated')},
    }


def test_every_pre_weighting_arm_is_paired_against_the_same_control(
    tmp_path: Path, monkeypatch,
) -> None:
    (tmp_path / 'oslom_configuration.json').write_text(json.dumps(_configuration()))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    arms = sources.werw_arms()
    assert {arm.pairs for arm in arms} == {540}
    assert all(arm.mean_delta < 0 for arm in arms)


def test_the_weighted_suite_pairs_both_methods_on_the_same_graphs(monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))

    rows = sources.weighted_suite()
    assert {row.arm for row in rows} == set(sources.WEIGHTED_ARMS.values())
    assert len({row.graphs for row in rows}) == 1
    assert len({row.subset_graphs for row in rows}) == 1


def _advogato_oslom(arm: str) -> sources.CoverShape:
    """Return one Advogato OSLOM row of `tab:cover-shape`."""
    return next(s for s in sources.cover_shapes()
                if s.corpus == 'Advogato' and s.method == 'OSLOM' and s.arm == arm)


def test_the_weights_more_than_halve_oslom_s_overlap_on_advogato() -> None:
    """The weights more than halve OSLOM's overlap on Advogato in `tab:cover-shape`."""
    weighted, unweighted = _advogato_oslom('weighted'), _advogato_oslom('unweighted')
    assert unweighted.overlap_pct / weighted.overlap_pct > 2


def test_one_werw_arm_wins_any_paired_comparison() -> None:
    """The WERW-Kpath variants share their paired comparisons, and only one wins any (comparison paper, Section 7.4).

    Unit weights, paired on the same comparisons, cost what the variants cost.
    """
    arms = sources.werw_arms()
    pairs = {arm.pairs for arm in arms}
    assert len(pairs) == 1, pairs
    winners = [arm for arm in arms if arm.wins]
    assert len(winners) == 1, winners
    # unit weights, which separate the scheme from the code path, are paired on the same comparisons
    unit = sources.unit_weight_arm()
    assert unit.arm.pairs == arms[0].pairs == unit.control_rows_equal
    assert min(arm.mean_delta for arm in arms) <= unit.arm.mean_delta <= max(arm.mean_delta for arm in arms), \
        'unit weights cost what the variants cost'


def test_permuting_the_weights_does_not_restore_the_overlap() -> None:
    """The overlap suppression survives permuted weights, which carry no signal."""
    for corpus in ('Advogato', 'Enron (internal)'):
        weighted = next(r for r in sources.permuted_weights(corpus) if r.method == 'oslom')
        unweighted = sources.weight_view(corpus, 'oslom', 'real', arm='unweighted')
        # each of the five permutations stays below half the unweighted configuration's overlap
        assert weighted.permutations == len(sources.PERMUTATION_VIEWS)
        assert weighted.permuted_overlap_range[1] < unweighted.overlap_pct / 2, corpus


def test_the_permutation_reached_only_the_weighted_path_on_both_corpora() -> None:
    """The permutation reaches only the weighted configuration, on both datasets (comparison paper, Section 7.2).

    The permutation is applied before the weights are withheld, so the unweighted configuration cannot move.
    """
    # only the weighted configuration is permuted, five times, each at the 20 seeds of its counterpart
    for corpus in sources.PERMUTATION_CORPORA.values():
        for method in ('oslom', 'slpa'):
            real = sources.weight_view(corpus, method, 'real')
            for view in sources.PERMUTATION_VIEWS:
                assert sources.weight_view(corpus, method, view).n_seeds == real.n_seeds == 20
    assert not [v for v in sources.weight_views() if v.arm == 'unweighted' and v.view != 'real']


def test_the_suppression_survives_permutation_on_the_informative_channel() -> None:
    r"""The overlap suppression survives permutation on Enron as on Advogato (comparison paper, Section 7.2).

    The permutation preserves the weight distribution and its variance, so the mechanism predicts persistence on both.
    """
    enron = next(r for r in sources.permutation_recovery('enron') if r.method == 'oslom')
    advogato = next(r for r in sources.permutation_recovery('advogato') if r.method == 'oslom')

    # the weighted configuration sits far below the unweighted one on both, and stays there
    for row in (enron, advogato):
        assert row.gap > 0, row.corpus
        assert row.recovered_fraction < 0.15, (row.corpus, row.recovered_fraction)

    # on Enron the permutation moves SLPA's overlap more than ten times as far as OSLOM recovers
    slpa = next(r for r in sources.permutation_recovery('enron') if r.method == 'slpa')
    assert abs(slpa.permuted_pct - slpa.weighted_pct) > 10 * abs(enron.recovered)
