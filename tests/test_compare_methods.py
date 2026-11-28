"""Tests for the selection protocols of `scripts/compare_methods.py`.

The oracle protocol chooses each graph's setting on that same graph. The held-out protocols must
never see the graph they score, must never beat the oracle, and must coincide with it for a method
that has only one setting.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    'compare_methods', Path(__file__).parent.parent / 'scripts' / 'compare_methods.py')
assert _SPEC is not None
assert _SPEC.loader is not None
compare = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare)

A = (('resolution', 0.5),)
B = (('resolution', 1.0),)


def _row(method: str, stem: str, mu: float, scores: dict) -> dict:
    return {'method': method, 'stem': stem, 'mu': mu, 'gt_omega': max(scores.values()),
            '_by_setting': dict(scores)}


def test_held_out_selection_never_sees_the_scored_graph() -> None:
    # setting A is best on g1 alone and B on g2 and g3, so held out, g1 is scored at B
    rows = [_row('Leiden', 'g1', 0.1, {A: 0.9, B: 0.5}),
            _row('Leiden', 'g2', 0.2, {A: 0.1, B: 0.6}),
            _row('Leiden', 'g3', 0.3, {A: 0.2, B: 0.7})]
    compare.add_protocols(rows)

    g1 = rows[0]
    assert g1['gt_omega'] == 0.9
    assert g1['gt_omega_heldout_graph'] == 0.5
    assert g1['heldout_graph_setting'] == dict(B)
    assert g1['gt_omega_default'] == 0.5
    assert g1['default_setting'] == dict(B)
    assert g1['gt_omega_median_setting'] == pytest.approx(0.7)
    assert all('_by_setting' not in r for r in rows)


def test_the_oracle_bounds_every_other_protocol() -> None:
    rows = [_row('OSLOM', f'g{i}', i / 10, {A: 0.1 * i, B: 0.5 - 0.05 * i}) for i in range(1, 6)]
    compare.add_protocols(rows)

    for row in rows:
        for field in ('gt_omega_heldout_graph', 'gt_omega_heldout_mu', 'gt_omega_median_setting'):
            assert row[field] <= row['gt_omega']


def test_a_single_setting_scores_the_same_under_every_protocol() -> None:
    rows = [_row('Leiden', f'g{i}', i / 10, {B: 0.3 + 0.1 * i}) for i in range(3)]
    compare.add_protocols(rows)

    for row in rows:
        assert row['gt_omega'] == row['gt_omega_heldout_graph'] == row['gt_omega_heldout_mu'] \
            == row['gt_omega_default'] == row['gt_omega_median_setting']


def test_leave_one_mu_out_excludes_every_graph_at_the_same_mu() -> None:
    rows = [_row('Leiden', 'a', 0.1, {A: 0.9, B: 0.1}),
            _row('Leiden', 'b', 0.1, {A: 0.9, B: 0.1}),
            _row('Leiden', 'c', 0.2, {A: 0.1, B: 0.9})]
    compare.add_protocols(rows)

    assert rows[0]['heldout_mu_setting'] == dict(B), 'chosen on graph c alone'
    assert rows[0]['heldout_graph_setting'] == dict(A), 'graph b shares mu but is another graph'


def test_a_default_missing_from_the_grid_is_reported_not_invented() -> None:
    rows = [_row('Leiden', 'g', 0.1, {A: 0.4})]
    warnings = compare.add_protocols(rows)

    assert rows[0]['gt_omega_default'] is None
    assert any('Leiden' in w for w in warnings)


def test_json_and_csv_renderings_of_a_setting_agree() -> None:
    assert compare._key({'threshold': 0.1, 'x': 'True'}, ['threshold', 'x']) == \
        compare._key({'threshold': '0.1', 'x': True}, ['threshold', 'x'])  # noqa: SLF001


def test_the_seeded_baselines_follow_the_suites_own_graphs() -> None:
    globs = compare._seeded_sweeps({'OSLOM': 'oslom_om3_lfr_mu*_on*_om*'})  # noqa: SLF001

    assert globs == {'Leiden': 'pbase_leiden_om3_lfr_mu*_on*_om*',
                     'ego-splitting': 'pbase_egosplit_om3_lfr_mu*_on*_om*',
                     'CD-DAWN': 'pbase_cddawn_om3_lfr_mu*_on*_om*'}


def test_the_committed_comparison_carries_every_protocol() -> None:
    import json  # noqa: PLC0415

    payload = json.loads(Path('runs/method_comparison.json').read_text())
    assert set(payload['protocols']) == set(compare.PROTOCOLS)
    for row in payload['rows']:
        assert row['gt_omega'] >= row['gt_omega_heldout_graph'] - 1e-12
        assert row['gt_omega_default'] is not None


def test_bundled_and_unbundled_size_settings_name_the_same_setting() -> None:
    """A sweep lists SLPA's three size keys either separately or bundled as `size_arm`."""
    unbundled = {'threshold': [0.1], 'min_community_size': [10], 'max_community_size': [150],
                 'target_size_range': [[30, 100]], 'use_dlpa_weights': [False]}
    bundled = {'threshold': [0.1], 'use_dlpa_weights': [False],
               'size_arm': [{'min_community_size': 10, 'max_community_size': 150,
                             'target_size_range': [30, 100]}]}
    assert compare._setting_names(unbundled) == compare._setting_names(bundled)  # noqa: SLF001
    assert 'werw_arm' not in compare._setting_names({'threshold': [0.1], 'werw_arm': [{}]})  # noqa: SLF001


def test_realisations_are_read_from_the_stem() -> None:
    assert compare._realisation('lfr_mu30_on300_om2') == 0  # noqa: SLF001
    assert compare._realisation('r07_om3_lfr_mu30_on300_om3') == 7  # noqa: SLF001


def test_a_replicate_glob_does_not_reach_into_another_suite(tmp_path) -> None:
    for name in ('pall_oslom_r01_lfr_mu10_on0_om2', 'pall_oslom_r01_om3_lfr_mu10_on0_om2'):
        (tmp_path / name).mkdir()
    globs = compare.SUITES['lfr-om2-replicated']['sweep']['OSLOM']

    found = [p.name for p in compare._run_dirs(tmp_path, globs)]  # noqa: SLF001
    assert found == ['pall_oslom_r01_lfr_mu10_on0_om2']


def test_the_other_indices_are_read_where_omega_selects_and_at_their_own_best() -> None:
    """NMI_max and F1 at Omega's setting, and each at its own best."""
    by_setting = {
        A: {'omega': 0.8, 'onmi': 0.6, 'f1': 0.9},
        B: {'omega': 0.7, 'onmi': 0.7, 'f1': 0.8},
    }
    out = compare._other_indices(by_setting)  # noqa: SLF001
    assert out == {'gt_onmi_at_omega': 0.6, 'gt_onmi': 0.7, 'gt_f1_at_omega': 0.9, 'gt_f1': 0.9}


def test_settings_tied_on_omega_are_averaged_for_the_other_indices() -> None:
    by_setting = {
        A: {'omega': 1.0, 'onmi': 0.6, 'f1': 0.9},
        B: {'omega': 1.0, 'onmi': 0.8, 'f1': 0.7},
    }
    out = compare._other_indices(by_setting)  # noqa: SLF001
    assert out['gt_onmi_at_omega'] == pytest.approx(0.7)
    assert out['gt_f1_at_omega'] == pytest.approx(0.8)


def _sweep(root: Path, name: str, stem: str, resolutions: dict[float, float]) -> None:
    """Write one sweep directory, with a manifest and one results row per setting."""
    import csv  # noqa: PLC0415
    import json  # noqa: PLC0415

    directory = root / name
    directory.mkdir()
    (directory / 'manifest.json').write_text(json.dumps({'grid': {'resolution': sorted(resolutions)}}))
    fields = ['graph_label', 'resolution', 'n_seeds', 'gt_overlap_pct', 'detected_n_communities', 'gt_omega_mean',
              'gt_omega_max', 'gt_onmi_mean', 'gt_f1_mean']
    with (directory / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for resolution, omega in resolutions.items():
            writer.writerow({'graph_label': stem, 'resolution': resolution, 'n_seeds': 5, 'gt_overlap_pct': 10.0,
                             'detected_n_communities': 100, 'gt_omega_mean': omega, 'gt_omega_max': omega,
                             'gt_onmi_mean': omega, 'gt_f1_mean': omega})


def test_two_sweeps_of_one_method_on_one_graph_are_one_grid(tmp_path) -> None:
    """The published grid and the scaled one (`pscl_`) pool into one record, the best setting over both."""
    stem = 'lfr10k_lfr_mu30_on1000_om2'
    _sweep(tmp_path, f'pall_leiden_{stem}', stem, {0.5: 0.40, 2.0: 0.60})
    _sweep(tmp_path, f'pscl_leiden_{stem}', stem, {5.0: 0.70, 10.0: 0.85})
    [row] = compare._read_sweeps(tmp_path, {'Leiden': ['pall_leiden_*', 'pscl_leiden_*']})  # noqa: SLF001
    assert row['gt_omega'] == 0.85
    assert row['settings'] == 4


def test_a_setting_run_in_two_sweeps_is_refused(tmp_path) -> None:
    stem = 'lfr10k_lfr_mu30_on1000_om2'
    _sweep(tmp_path, f'pall_leiden_{stem}', stem, {2.0: 0.60})
    _sweep(tmp_path, f'pscl_leiden_{stem}', stem, {2.0: 0.61, 5.0: 0.70})
    with pytest.raises(ValueError, match='ran in two sweeps'):
        compare._read_sweeps(tmp_path, {'Leiden': ['pall_leiden_*', 'pscl_leiden_*']})  # noqa: SLF001


def test_a_grid_returned_in_part_is_refused(tmp_path) -> None:
    """A graph maximized over more settings than the others would be favoured by the selection."""
    for stem in ('lfr10k_lfr_mu30_on1000_om2', 'lfr10k_lfr_mu40_on1000_om2'):
        _sweep(tmp_path, f'pall_leiden_{stem}', stem, {2.0: 0.60})
    _sweep(tmp_path, 'pscl_leiden_lfr10k_lfr_mu30_on1000_om2', 'lfr10k_lfr_mu30_on1000_om2', {5.0: 0.70})
    with pytest.raises(ValueError, match='different numbers of settings'):
        compare._read_sweeps(tmp_path, {'Leiden': ['pall_leiden_*', 'pscl_leiden_*']})  # noqa: SLF001


def test_the_large_suites_pool_every_campaign_that_ran_their_grids() -> None:
    sweeps = compare.SUITES['lfr50k-replicated']['sweep']
    assert {glob.split('_lfr50k')[0] for glob in sweeps['OSLOM']} == {
        'pall_oslomdef', 'posl_oslom', 'posl_oslomt', 'pall_oslomdef_r[0-9][0-9]', 'posl_oslom_r[0-9][0-9]',
        'posl_oslomt_r[0-9][0-9]'}
    assert {glob.split('_')[0] for glob in sweeps['Leiden']} == {'pall', 'pscl', 'psxt'}
    # the 1,000-node suites pool the grids continued past their edges (`pext_`), CD-DAWN's as two sweeps
    replicated = compare.SUITES['lfr-om2-replicated']['sweep']
    assert {glob.split('_')[0] for glob in replicated['Leiden']} == {'pall', 'pbase', 'pext'}
    assert {glob.split('_lfr')[0] for glob in replicated['CD-DAWN'] if glob.startswith('pext')} == {
        'pext_cddawn', 'pext_cddawnr', 'pext_cddawn_r[0-9][0-9]', 'pext_cddawnr_r[0-9][0-9]'}
    assert not any(glob.startswith('pext') for glob in replicated['OSLOM'])
    # `poth_` continues OSLOM's threshold at 1,000 nodes, and `psed_` both open tops at 10,000 nodes alone
    assert {glob.split('_lfr')[0] for glob in replicated['OSLOM'] if glob.startswith('poth')} == {
        'poth_oslom', 'poth_oslom_r[0-9][0-9]'}
    # `potp_` continues both of OSLOM's tops past `poth_`'s, as two sweeps
    assert {glob.split('_lfr')[0] for glob in replicated['OSLOM'] if glob.startswith('potp')} == {
        'potp_oslom', 'potp_oslom_r[0-9][0-9]', 'potp_oslomc', 'potp_oslomc_r[0-9][0-9]'}
    ten = compare.SUITES['lfr10k-replicated']['sweep']
    assert {glob.split('_')[0] for glob in ten['OSLOM']} == {'pall', 'psed'}
    assert {glob.split('_')[0] for glob in ten['ego-splitting']} == {'pall', 'pscl', 'psxt', 'psed'}
    assert not any('psed' in glob for method in sweeps.values() for glob in method)


def test_every_sweep_of_a_graph_is_pooled_and_a_tie_stays_with_the_published_grid(tmp_path) -> None:
    """The cover-reading scripts select over the whole grid, not over whichever sweep directory was read last."""
    import json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    stem = 'lfr_mu30_on100_om2'

    def labelled(name: str, resolutions: dict[float, float]) -> None:
        shutil.rmtree(tmp_path / name, ignore_errors=True)
        _sweep(tmp_path, name, stem, resolutions)
        manifest = tmp_path / name / 'manifest.json'
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'graph_label': stem}))

    labelled(f'pbase_leiden_{stem}', {1.0: 0.70, 2.0: 0.80})
    labelled(f'pext_leiden_{stem}', {4.0: 0.80, 8.0: 0.60})
    dirs = compare.by_graph(tmp_path, ['pbase_leiden_*', 'pext_leiden_*'])[stem]
    assert [d.name for d in dirs] == [f'pbase_leiden_{stem}', f'pext_leiden_{stem}']
    row, holder = compare.selected_row(dirs)
    assert (float(row['resolution']), holder.name) == (2.0, f'pbase_leiden_{stem}')
    labelled(f'pext_leiden_{stem}', {4.0: 0.90, 8.0: 0.60})
    row, holder = compare.selected_row(dirs)
    assert (float(row['resolution']), holder.name) == (4.0, f'pext_leiden_{stem}')


def test_a_sampled_cell_is_completed_exactly_or_marked(tmp_path) -> None:
    """A sampled accuracy entry is replaced where it was scored exactly, and otherwise recorded as a sampled reading."""
    import csv  # noqa: PLC0415
    import json  # noqa: PLC0415

    stem = 'lfr50k_lfr_mu30_on1000_om2'
    _sweep(tmp_path, f'pall_leiden_{stem}', stem, {1.0: 0.20, 2.0: 0.80})
    results = tmp_path / f'pall_leiden_{stem}' / 'results.csv'
    rows = list(csv.DictReader(results.open()))
    for i, row in enumerate(rows):
        row['combination_id'] = f'c{i}'
        row['gt_omega_sampled_seeds'] = '5' if row['resolution'] == '1.0' else ''
    with results.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    [read] = compare._read_sweeps(tmp_path, {'Leiden': f'pall_leiden_{stem}'})  # noqa: SLF001
    compare.add_protocols([read])
    # the oracle picks 2.0, which was not sampled, and Leiden's documented default is 1.0, which was
    assert read['sampled_readings'] == ['default', 'median_setting']
    exact = {'cells': [{'run_dir': f'pall_leiden_{stem}', 'combination_id': 'c0', 'seeds': 5,
                        'gt_omega_mean': 0.25, 'gt_omega_max': 0.30}]}
    (tmp_path / compare.EXACT_ACCURACY).write_text(json.dumps(exact))
    [read] = compare._read_sweeps(tmp_path, {'Leiden': f'pall_leiden_{stem}'})  # noqa: SLF001
    compare.add_protocols([read])
    assert read['sampled_readings'] == []
    assert read['gt_omega_median_setting'] == (0.25 + 0.80) / 2
