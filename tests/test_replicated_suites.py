"""The planted families over ten realizations, and the real graphs' configurations on them."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks import cover_store
from coverchecks.report import sources

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load('compare_methods')
stability = _load('analyse_stability_accuracy')


# --- what the families are --------------------------------------------------------------------------


def test_every_family_is_read_over_ten_realisations_of_every_method() -> None:
    for suite in sources.COMPARISON_SUITES:
        scores = sources.method_scores(suite)
        methods = {s.method for s in scores}
        assert methods == {'OSLOM', 'SLPA', 'Leiden', 'ego-splitting', 'CD-DAWN'}, suite
        for method in methods:
            mine = [s for s in scores if s.method == method]
            assert len(mine) == 360, (suite, method)
            assert {sources.realisation_of(s.stem) for s in mine} == set(range(10)), (suite, method)


def test_every_method_ran_five_seeds_per_setting() -> None:
    """On the main suite every method ran five seeds per setting (criteria paper, Section 6.1).

    Of the methods only the comparison paper compares, CPMd and link communities are deterministic and ran once per
    setting, and CoDA ran five seeds.
    """
    once = set(sources.FAMILY_METHODS) - {'CoDA'}
    for suite, name in sources.COMPARISON_SUITES.items():
        for row in sources.run(name)['rows']:
            seeds = 1 if row['method'] in once else 5
            assert row['runs'] == seeds * row['settings'], (suite, row['method'], row['stem'])


def test_realisation_zero_is_the_published_sweeps_for_the_swept_methods() -> None:
    """The first realization of OSLOM and SLPA is the sweep that the first-realization tables read."""
    for family in sources.COMPARISON_SUITES:
        first = {(s.method, s.stem): s.gt_omega for s in sources.method_scores(f'{family}-r0')}
        for score in sources.method_scores(family):
            if score.method in ('OSLOM', 'SLPA') and sources.realisation_of(score.stem) == 0:
                # both grids extend past the original ones (SLPA's `pext_`, OSLOM's `poxt_`), so the pooled score
                # can only rise, and equals the original wherever the selected setting lies inside the original grid
                published = first[score.method, score.stem]
                setting = dict(score.selected_setting)
                if score.method == 'SLPA':
                    inside = float(setting['threshold']) <= 0.2
                else:
                    inside = (float(setting['threshold']) in {0.05, 0.1, 0.2}
                              and float(setting['coverage']) in {0.1, 0.3, 0.5, 0.7, 0.9})
                assert score.gt_omega == published if inside else score.gt_omega >= published, (family, score.stem)


def test_held_out_selection_never_sees_its_own_parameter_set() -> None:
    """Held-out selection excludes the other realizations of the scored graph's parameter set."""
    def graph(stem: str, scores: dict) -> dict:
        return {'method': 'X', 'stem': stem, 'mu': 0.3, '_by_setting': {(('t', a),): v for a, v in scores.items()}}

    rows = [
        graph('lfr_mu30_on0_om2', {1: 0.9, 2: 0.1}),
        graph('r01_lfr_mu30_on0_om2', {1: 0.9, 2: 0.1}),  # another realization, pulling the choice to setting 1
        graph('lfr_mu40_on0_om2', {1: 0.2, 2: 0.3}),
    ]
    compare.add_protocols(rows)
    assert rows[0]['heldout_graph_setting'] == {'t': 2}
    assert rows[0]['gt_omega_heldout_graph'] == 0.1


# --- the criteria paper's findings over ten realizations ---------------------------------------------------


def test_oslom_leads_on_the_graphs_with_planted_overlap_in_every_realisation() -> None:
    spread = sources.realisation_margins('OSLOM', scope=sources.OVERLAPPING[0])
    assert len(spread) == 10
    assert all(margin > 0 for margin in spread.values())


def test_the_whole_suite_margin_is_significant_at_the_best_setting_but_not_held_out() -> None:
    """OSLOM's lead is significant at each graph's best setting, and not held out (criteria paper, Section 6.2)."""
    whole = {protocol: next(c for c in sources.compare_subsets('OSLOM', protocol=protocol)
                            if c.subset == sources.SUBSETS[0][0]) for protocol in ('oracle', 'heldout_graph')}
    assert whole['oracle'].margin > 0
    assert whole['oracle'].p_value < 0.05
    assert 0 < whole['heldout_graph'].margin < whole['oracle'].margin
    assert whole['heldout_graph'].p_value > 0.05
    assert whole['heldout_graph'].wins < whole['heldout_graph'].compared / 2, 'fewer wins than losses, held out'


def test_the_zero_overlap_margin_is_close_to_but_not_exactly_zero() -> None:
    """The first realization is exact (`test_method_comparison`), and ten realizations are within 0.005 of it."""
    margins = sources.margin_over_baseline(sources.method_scores(), 'OSLOM')
    ceiling = [m.gt_omega for m in margins if m.mu <= sources.DETECTABLE_MU and m.planted_overlap == 0]
    assert len(ceiling) == 50
    assert 0 < max(abs(m) for m in ceiling) < 0.005


def test_the_selection_protocol_decides_the_whole_suite_comparison() -> None:
    """OSLOM leads at the defaults and, by less, at each graph's best setting, but not held out."""
    readings = {r.protocol: r.winner[sources.SUBSETS[0][0]] for r in sources.protocol_readings()}
    assert readings['default'].margin > readings['oracle'].margin > 0
    assert max(readings['default'].p_value, readings['oracle'].p_value) < 0.05
    assert readings['heldout_graph'].p_value > 0.05


def test_the_protocol_decides_the_three_membership_comparison() -> None:
    """On the three-membership suite the same runs put OSLOM below, level with, or above the baseline, by protocol.

    Held out it is significantly below, at each graph's best setting and at the defaults it is not separated, and at the
    median setting it is significantly above (criteria paper, Section 6.2).
    """
    whole = {protocol: next(c for c in sources.compare_subsets('OSLOM', suite='lfr-om3', protocol=protocol)
                            if c.subset == sources.SUBSETS[0][0])
             for protocol in ('heldout_graph', 'oracle', 'default', 'median_setting')}
    assert whole['heldout_graph'].margin < 0
    assert whole['heldout_graph'].p_value < 0.05
    assert min(whole['oracle'].p_value, whole['default'].p_value) > 0.05
    assert whole['median_setting'].margin > 0
    assert whole['median_setting'].p_value < 0.05


def test_the_selected_cover_is_the_one_the_score_is_read_at() -> None:
    """The partition baseline's community count is recorded at its selected resolution (criteria paper, Section 6.3)."""
    for cover in sources.baseline_at_selection(mu=0.8):
        assert cover.resolution in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)  # the original grid and `pext_`
        assert cover.k > 0
    first = sources.baseline_at_selection('lfr-om2-r0', mu=0.8)
    assert sorted(c.k for c in first) == [29.0, 33.0, 55.0, 58.0], 'the counts first published'


# --- the recorded shape fallback -----------------------------------------------------------------------------


@pytest.mark.deposit
def test_the_recorded_shape_is_the_shape_of_the_covers() -> None:
    """Where a sweep's covers are absent its own shape columns are read, and they agree with the covers' shape."""
    directory = ROOT / 'runs' / 'wbat_oslom_r01_wlfr_mu60_on300_om2'
    if not (directory / 'results.csv').exists():  # a later realization's sweep, which the deposit carries
        pytest.skip("the sweep's results are in the deposit (runs.tar.gz, not restored)")  # ty: ignore[too-many-positional-arguments]
    try:  # loose in the run folder, or read from the deposit's archive in place
        folder = cover_store.covers_dir(directory)
    except cover_store.MissingCoversError:
        pytest.skip("the sweep's covers are in the deposit (not on this machine)")  # ty: ignore[too-many-positional-arguments]
    checked = 0
    for row in csv.DictReader((directory / 'results.csv').open()):
        covers = folder / f"{row['combination_id']}.json"
        if covers.exists():
            shape = stability.cover_shape(json.loads(covers.read_text()))
            assert stability._recorded_shape(row) == {  # noqa: SLF001
                'debris_pct': pytest.approx(shape['debris_pct']), 'k_above_floor': pytest.approx(shape['k_above_floor'])}
            checked += 1
    assert checked


def test_a_sweep_without_recorded_shape_gives_none() -> None:
    assert stability._recorded_shape({'shape_debris_pct_mean': ''}) == {}  # noqa: SLF001


def test_the_two_seed_agreements_never_share_a_column() -> None:
    """Some sweeps record `onmi` and others `onmi_max`, two different variants kept in separate columns."""
    assert set(stability.OPTIONAL_COLUMNS.values()) == {'stability_onmi', 'stability_onmi_max', 'stability_ari'}
    assert not set(stability.OPTIONAL_COLUMNS) & set(stability.COLUMNS)


# --- the real graphs' configurations on the planted families -------------------------------------------------


def test_the_real_graphs_configurations_ran_on_every_family() -> None:
    graphs = {suite: {p.stem for p in sources.setting_points(f'{suite}-realdata')} for suite in sources.REALDATA_CONFIG_SUITES}
    assert {suite: len(stems) for suite, stems in graphs.items()} == {'lfr-om2': 360, 'lfr-om3': 36, 'sbm': 36}


def test_the_configurations_are_read_at_their_real_data_settings() -> None:
    """OSLOM is read at the Enron setting and SLPA at r = 0.15, the settings of `tab:cover-shape`."""
    assert sources.REALDATA_SETTINGS['OSLOM'] == {'threshold': 0.1, 'coverage': 0.5}
    for row in sources.run('c3_enron.json'):
        if row['method'] == 'slpa':
            assert row['threshold'] == sources.REALDATA_SETTINGS['SLPA']['threshold']


def test_stability_rewards_very_small_communities_only_where_detection_has_failed() -> None:
    """On the planted families, stability rewards very small communities only in the block-model suite at high mixing.

    The association appears beyond the detectability boundary, and reverses below it (criteria paper, Section 5.2).
    """
    cells = {(c.suite, c.stratum): c for c in sources.realdata_configs()}
    assert [key for key, c in cells.items() if c.rho_debris_stability > 0] == [('sbm', 'beyond')]
    assert cells['sbm', 'beyond'].accuracy['SLPA'] < 0.01
    for (_, stratum), cell in cells.items():
        if stratum == 'detectable':
            assert cell.rho_debris_stability < 0
            assert cell.stable_right >= 0.85 * cell.compared
        assert cell.within_slpa is not None
        assert cell.within_slpa < 0


def test_the_parameter_spreads_read_every_realisation_and_the_first_still_reproduces() -> None:
    """`tab:inertness` reads OSLOM's whole grid on the main suite and its original grid on the weighted suite.

    Each is read over ten realizations, and the weighted suite's first realization gives a spread of 0.0170.
    """
    rows = {(row.suite, row.axis): row for row in sources.inertness()}
    lfr = [rows['unweighted suite', axis] for axis in ('threshold', 'coverage')]
    assert [row.levels for row in lfr] == [13, 8], 'the whole grid, as every 1,000-node comparison ran it'
    margin = next(c for c in sources.compare_subsets('OSLOM') if c.subset == sources.SUBSETS[0][0]).margin
    assert min(row.spread for row in lfr) > 5 * margin, \
        "far larger than the whole-suite margin, as the comparison paper's §5.2 says"
    weighted = [row for row in rows.values() if row.suite != 'unweighted suite']
    assert {(row.axis, row.levels) for row in weighted} == {('threshold', 3), ('coverage', 5)}, 'the original grid'
    assert max(row.spread for row in weighted) < 0.02
    with sources.first_realisation():
        first = sources.inertness()
        assert {row.levels for row in first if row.suite == 'unweighted suite'} == {13, 8}
        assert round(max(row.spread for row in first if row.suite != 'unweighted suite'), 4) == 0.0170
