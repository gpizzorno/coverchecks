"""The configurations on the real graphs at 20 seeds, and the merge that completes their Omega."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'merge_real_weight_arms', Path(__file__).parent.parent / 'scripts' / 'merge_real_weight_arms.py')
assert _SPEC is not None
assert _SPEC.loader is not None
merge = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(merge)


def test_every_reported_arm_ran_twenty_seeds() -> None:
    assert {shape.n_seeds for shape in sources.cover_shapes()} == {20}
    assert all(shape.omega_interval is not None for shape in sources.cover_shapes())


def test_c3_reproduces_the_published_seed_42_covers() -> None:
    """The 20-seed run places every hub exactly as the first run's seed-42 cover did.

    The two runs rank different top tens (the first by in + out degree, the second by distinct neighbours), so the
    comparison is over the hubs both name.
    """
    for first, c3 in (('enron_diagnostics.json', 'c3_enron.json'), ('enron_full_diagnostics.json', 'c3_enron_full.json')):
        before = {(row['method'], row['arm']): {h['node']: h for h in row['hubs']} for row in sources.run(first)}
        for row in sources.run(c3):
            assert 'rescored' in row, c3
            old = before[row['method'], row['arm']]
            shared = [h for h in row['hubs'] if h['node'] in old]
            assert len(shared) >= 5, (c3, row['method'], row['arm'])
            for hub in shared:
                assert (hub['n_memberships'], hub['community_sizes']) == \
                    (old[hub['node']]['n_memberships'], old[hub['node']]['community_sizes']), hub['node']


def test_the_weighted_code_path_suppresses_overlap_without_the_weights() -> None:
    """At unit weights, OSLOM's weighted code path still suppresses overlap (comparison paper, Section 7.2)."""
    for corpus in ('Advogato', 'Enron (internal)'):
        constant = sources.weight_view(corpus, 'oslom', 'constant')
        unweighted = sources.weight_view(corpus, 'oslom', 'real', arm='unweighted')
        assert constant.overlap_pct < unweighted.overlap_pct / 1.5, corpus


def test_permutation_removes_label_propagations_weight_effect_on_the_trust_network() -> None:
    """Under permuted weights SLPA, unlike OSLOM, returns to its unweighted overlap (comparison paper, Section 7.2)."""
    [slpa] = [p for p in sources.permuted_weights('Advogato') if p.method == 'slpa']
    unweighted = sources.weight_view('Advogato', 'slpa', 'real', arm='unweighted').overlap_pct
    assert abs(slpa.permuted_overlap_pct - unweighted) < abs(slpa.permuted_overlap_pct - slpa.overlap_pct)
    [oslom] = [p for p in sources.permuted_weights('Advogato') if p.method == 'oslom']
    oslom_unweighted = sources.weight_view('Advogato', 'oslom', 'real', arm='unweighted').overlap_pct
    assert abs(oslom.permuted_overlap_pct - oslom.overlap_pct) < abs(oslom.permuted_overlap_pct - oslom_unweighted)


def test_identical_seeds_differ_by_nothing() -> None:
    values = [0.1 * i for i in range(20)]
    diff = merge.paired_mean_difference(values, values)
    assert diff['difference'] == diff['low'] == diff['high'] == 0.0


def test_a_uniform_shift_is_resolved_and_sized() -> None:
    low = [0.3 + 0.01 * i for i in range(20)]
    high = [value + 0.05 for value in low]
    diff = merge.paired_mean_difference(high, low)
    assert diff['difference'] == pytest.approx(0.05)
    assert diff['low'] == pytest.approx(0.05)
    assert diff['share_positive'] == 1.0


def _sampled_row() -> dict:
    pairs = [{'seeds': [42, 43], 'omega_sampled': 0.50}, {'seeds': [42, 44], 'omega_sampled': 0.60},
             {'seeds': [43, 44], 'omega_sampled': 0.70}]
    return {'omega_sampled_mean': 0.6, 'stability_skipped': 'over budget', 'agreement_pairs': pairs}


def _exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pairs: list[dict]) -> None:
    import json  # noqa: PLC0415

    path = tmp_path / 'c3_omega_exact.json'
    summary = dict.fromkeys(merge.OMEGA_SUMMARY, 0.61)
    path.write_text(json.dumps({'arms': [{'file': 'x_slpa_weighted_real.json', **summary, 'pairs': pairs}]}))
    monkeypatch.setattr(merge, 'EXACT_OMEGA', path)
    monkeypatch.setattr(merge, '_EXACT', {})


def test_a_sampled_row_is_completed_with_the_exact_values_and_keeps_its_estimate(tmp_path, monkeypatch) -> None:
    """The merge fills the enumerated keys and every pair's exact value, and the estimate stays as recorded."""
    _exact(tmp_path, monkeypatch, [{'seeds': [42, 43], 'omega': 0.51}, {'seeds': [42, 44], 'omega': 0.61},
                                   {'seeds': [43, 44], 'omega': 0.71}])
    row = merge.exact_omega('x_slpa_weighted_real.json', _sampled_row())
    assert row['omega_method'] == 'moments'
    assert all(row[key] == 0.61 for key in merge.OMEGA_SUMMARY)
    assert [pair['omega'] for pair in row['agreement_pairs']] == [0.51, 0.61, 0.71]
    assert [pair['omega_sampled'] for pair in row['agreement_pairs']] == [0.50, 0.60, 0.70]
    assert row['omega_sampled_mean'] == 0.6
    assert row['stability_skipped'] == 'over budget'
    enumerated = {'omega_mean': 0.4, 'agreement_pairs': []}
    assert merge.exact_omega('y.json', enumerated) is enumerated, 'an enumerated row passes unchanged'


def test_the_merge_refuses_an_exact_record_for_other_seed_pairs(tmp_path, monkeypatch) -> None:
    _exact(tmp_path, monkeypatch, [{'seeds': [42, 43], 'omega': 0.51}])
    with pytest.raises(ValueError, match='other seed pairs'):
        merge.exact_omega('x_slpa_weighted_real.json', _sampled_row())
    with pytest.raises(ValueError, match='no exact record'):
        merge.exact_omega('z_slpa_weighted_real.json', _sampled_row())


def test_every_merged_arm_is_exact() -> None:
    """No merged row carries a sampled Omega in place of the exact one."""
    for name in ('c3_advogato.json', 'c3_enron.json', 'c3_enron_full.json'):
        assert all(row.get('omega_mean') is not None for row in sources.run(name)), name
    assert not any(view.omega_sampled for view in sources.weight_views())
    check = sources.omega_by_moments()
    assert len(check.arms) == 11
    assert check.identical == check.checked_pairs > 10_000
