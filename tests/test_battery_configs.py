"""Tests of the campaign config generator (`scripts/make_battery_configs.py`).

Each method's setting count is the count of the grid both papers' results were built on.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from coverchecks.cluster.grid import expand_grid
from coverchecks.scoring import flatten_arms

_SPEC = importlib.util.spec_from_file_location(
    'make_battery_configs', Path(__file__).parent.parent / 'scripts' / 'make_battery_configs.py')
assert _SPEC is not None
assert _SPEC.loader is not None
generator = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(generator)

ROW = {'stem': 'lfr_mu30_on300_om2', 'dataset': 'lfr:lfr_mu30_on300_om2', 'n_nodes': 1000,
       'realised_mu': 0.3512, 'overlap_pct': 30.0}
WEIGHTED_ROW = {**ROW, 'stem': 'wlfr_mu30_on300_om2', 'dataset': 'lfr:wlfr_mu30_on300_om2',
                'weighted': True, 'weight_mu': 0.3}


def _configs(campaign: str, row: dict, tmp_path: Path) -> dict[str, dict]:
    written = generator.build(campaign, [row], tmp_path)
    return {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in written}


def _settings(config: dict) -> int:
    return len(expand_grid(config['grid'], config['graph_label']))


def test_the_planted_grids_are_the_papers(tmp_path) -> None:
    configs = _configs('planted-all', ROW, tmp_path)

    assert {name: _settings(c) for name, c in configs.items()} == {
        'oslom': 15, 'slpa': 16, 'leiden': 4, 'egosplit': 12, 'cddawn': 9}
    assert all(c['n_seeds'] >= 5 and c['keep_covers'] for c in configs.values())


def test_the_baselines_campaign_runs_only_the_three_unseeded_methods(tmp_path) -> None:
    assert set(_configs('planted-baselines', ROW, tmp_path)) == {'leiden', 'egosplit', 'cddawn'}


def test_the_weighted_battery_crosses_every_weight_view(tmp_path) -> None:
    configs = _configs('weighted-battery', WEIGHTED_ROW, tmp_path)

    # 15 OSLOM settings, two depths, and eight weight views (none, real, constant, and five permutations)
    assert _settings(configs['oslom']) == 15 * 2 * 8
    assert _settings(configs['leiden']) == 4 * 8
    assert configs['oslom']['n_seeds'] >= 20
    modes = [flatten_arms(c)['weights']
             for c in expand_grid(configs['leiden']['grid'], 'x')]
    assert sorted(set(modes)) == ['constant', 'none', 'permuted', 'real']


def test_the_weighted_battery_refuses_an_unweighted_suite(tmp_path) -> None:
    with pytest.raises(ValueError, match='not weighted'):
        generator.build('weighted-battery', [ROW], tmp_path)


def test_raw_slpa_has_size_shaping_off(tmp_path) -> None:
    configs = _configs('realdata-configs', ROW, tmp_path)
    for combo in expand_grid(configs['slparaw']['grid'], 'x'):
        flat = flatten_arms(combo)
        assert flat['min_community_size'] is None
        assert flat['max_community_size'] is None
        assert flat['target_size_range'] is None
        assert flat['max_iterations'] == 50
    depths = {tuple(sorted(flatten_arms(c)['depth_arm'].items()))
              for c in expand_grid(configs['oslomd3']['grid'], 'x')}
    assert depths == {(('higher_runs', 3), ('runs', 3))}


def test_every_config_plans(tmp_path) -> None:
    """Each config is valid input to `coverchecks.cluster plan`."""
    for campaign, row in (('planted-all', ROW), ('weighted-battery', WEIGHTED_ROW),
                          ('realdata-configs', ROW)):
        for config in _configs(campaign, row, tmp_path / campaign).values():
            assert config['method'] in {'oslom', 'slpa', 'leiden', 'ego_splitting', 'cd_dawn'}
            assert config['dataset'].startswith('lfr:')
            assert config['max_tasks'] >= 1
            assert config['stability_metrics'] == ['omega', 'onmi_max']


def test_the_plan_list_names_every_sweep_the_plan_script_does(tmp_path) -> None:
    """`PLAN.tsv` and `PLAN.sh` list the same sweeps in the same order."""
    written = generator.build('planted-all', [ROW], tmp_path)
    generator.write_plans(written, tmp_path)

    from coverchecks.cluster.queue import read_plan_list  # noqa: PLC0415

    listed = read_plan_list(tmp_path / 'PLAN.tsv')
    scripted = [line.split()[-3:] for line in (tmp_path / 'PLAN.sh').read_text().splitlines()
                if line.startswith('python -m coverchecks.cluster plan ')]
    assert [(str(c), str(r)) for c, r in listed] == [(c, r) for c, _, r in scripted]
    assert [(c, r) for c, r in listed] == [(p, Path(r)) for p, r in written]
    assert len(listed) == 5


def _modes(config: dict) -> list[str]:
    return sorted({flatten_arms(c)['weights'] for c in expand_grid(config['grid'], 'x')})


def test_the_weight_map_compares_only_the_two_arms_at_the_planted_protocol(tmp_path) -> None:
    """The contrast suite's campaign runs OSLOM and Leiden unweighted and weighted, at five seeds, without SLPA."""
    configs = _configs('weight-map', WEIGHTED_ROW, tmp_path)

    assert set(configs) == {'oslom', 'leiden'}
    assert _settings(configs['oslom']) == 15 * 2 * 2
    assert _settings(configs['leiden']) == 4 * 2
    assert _modes(configs['oslom']) == _modes(configs['leiden']) == ['none', 'real']
    assert {c['n_seeds'] for c in configs.values()} == {5}


def test_the_realistic_battery_keeps_the_code_path_control_and_the_real_data_slpa(tmp_path) -> None:
    """The real-weight suite's campaign runs 20 seeds on no, real, and constant weights, and SLPA unshaped."""
    configs = _configs('realistic-battery', WEIGHTED_ROW, tmp_path)

    assert set(configs) == {'oslom', 'slparaw', 'leiden'}
    assert _settings(configs['oslom']) == 15 * 2 * 3
    assert all(_modes(c) == ['constant', 'none', 'real'] for c in configs.values())
    assert {c['n_seeds'] for c in configs.values()} == {20}
    assert {c['grid']['size_arm'][0]['min_community_size'] for c in [configs['slparaw']]} == {None}


def test_every_weighted_campaign_refuses_an_unweighted_suite(tmp_path) -> None:
    for campaign in ('weighted-battery', 'weight-map', 'realistic-battery'):
        with pytest.raises(ValueError, match='not weighted'):
            generator.build(campaign, [ROW], tmp_path)


def test_campaigns_that_differ_in_design_never_share_a_run_directory(tmp_path) -> None:
    """A combination id hashes parameter values, so two designs in one directory would mix rows."""
    runs = {campaign: {r for _, r in generator.build(campaign, [WEIGHTED_ROW], tmp_path / campaign)}
            for campaign in ('weighted-battery', 'weight-map', 'realistic-battery')}
    assert not (runs['weighted-battery'] & runs['weight-map'])
    assert not (runs['weighted-battery'] & runs['realistic-battery'])
    assert not (runs['weight-map'] & runs['realistic-battery'])


def test_the_transfer_campaign_runs_every_method_on_the_real_graphs(tmp_path) -> None:
    """The transfer campaign runs every method on email-Eu-core and the five subsamples, OSLOM at three depths."""
    written = generator.build('realdata-transfer', generator.REALDATA_GRAPHS, tmp_path)
    configs = {path.name: yaml.safe_load(path.read_text()) for path, _ in written}

    assert {c['dataset'] for c in configs.values()} == {
        'email-eu-core', *(f'wikitopcats:sub0{i}' for i in range(5))}
    oslom = configs['oslom_email_eu_core.yaml']
    depths = {(d['runs'], d['higher_runs']) for d in oslom['grid']['depth_arm']}
    assert depths == {(3, 3), (10, 50), (20, 50)}
    assert _settings(oslom) == 15 * 3
    raw = configs['slparaw_wikitopcats_sub00.yaml']
    assert _settings(raw) == 5 * 2 * 2
    assert raw['grid']['size_arm'] == [generator.SLPA_RAW_ARM]
    methods = {c['method'] for c in configs.values()}
    assert methods == {'oslom', 'slpa', 'leiden', 'ego_splitting', 'cd_dawn'}
    assert {c['n_seeds'] for c in configs.values()} == {5}
    assert all(r.startswith('runs/rtrans_') for _, r in written)


def test_the_default_oslom_design_is_the_default_the_comparison_scores(tmp_path) -> None:
    """For 50,000 nodes, OSLOM runs at its documented default alone, under its own sweep name."""
    compare_spec = importlib.util.spec_from_file_location(
        'compare_methods', Path(__file__).parent.parent / 'scripts' / 'compare_methods.py')
    assert compare_spec is not None
    assert compare_spec.loader is not None
    compare = importlib.util.module_from_spec(compare_spec)
    compare_spec.loader.exec_module(compare)

    written = generator.build('planted-all', [ROW], tmp_path, oslom_grid='default')
    configs = {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in written}

    assert 'oslom' not in configs
    [setting] = expand_grid(configs['oslomdef']['grid'], 'x')
    assert {k: setting[k] for k in ('threshold', 'coverage')} == compare.DEFAULT_SETTINGS['OSLOM']
    assert _settings(configs['slpa']) == 16, 'the other methods keep their grids'
    assert any('pall_oslomdef_' in run for _, run in written)


def test_the_scaled_campaign_multiplies_only_the_resolution_by_the_graph_size(tmp_path) -> None:
    """The partition baseline and ego-splitting run their 1,000-node resolution grids times n / 1,000."""
    large = {**ROW, 'stem': 'lfr10k_lfr_mu30_on1000_om2', 'dataset': 'lfr-large:lfr10k_lfr_mu30_on1000_om2',
             'n_nodes': 10_000}
    configs = _configs('planted-scaled', large, tmp_path)
    assert set(configs) == {'leiden', 'egosplit'}
    assert configs['leiden']['grid'] == {'resolution': [5.0, 10.0, 15.0, 20.0]}
    ego = configs['egosplit']['grid']
    assert ego['resolution'] == [5.0, 10.0, 15.0]
    assert {k: v for k, v in ego.items() if k != 'resolution'} == {
        k: v for k, v in generator.EGO_GRID.items() if k != 'resolution'}
    assert {name: _settings(c) for name, c in configs.items()} == {'leiden': 4, 'egosplit': 12}
    assert all(c['n_seeds'] == 5 and c['keep_covers'] for c in configs.values())


def test_the_scaled_campaign_never_shares_a_run_directory_with_the_paper_grids(tmp_path) -> None:
    """A combination id hashes the resolution, so the scaled sweeps get their own prefix rather than joining `pall_`."""
    written = generator.build('planted-scaled', [ROW], tmp_path / 'scaled')
    assert all(run.startswith('runs/pscl_') for _, run in written)
    configs = _configs('planted-scaled', ROW, tmp_path / 'unit')
    assert configs['leiden']['grid'] == generator.LEIDEN_GRID, 'a 1,000-node graph keeps the published grid'


def test_the_extended_grids_add_only_settings_outside_the_published_ones(tmp_path) -> None:
    """The pooled grid is the published one plus the extension, with no setting run twice."""
    extended = {name: expand_grid(c['grid'], 'x') for name, c in _configs('planted-extended', ROW, tmp_path / 'e').items()}
    published = {name: expand_grid(c['grid'], 'x') for name, c in _configs('planted-all', ROW, tmp_path / 'p').items()}
    keys = {'leiden': ('resolution',), 'egosplit': ('local', 'min_community_size', 'resolution'),
            'slpa': ('threshold', 'min_community_size', 'use_dlpa_weights'), 'cddawn': ('rho0', 'theta0')}

    def settings(rows: list[dict], names: tuple[str, ...]) -> set[tuple]:
        return {tuple(flatten_arms(row).get(n) for n in names) for row in rows}

    for name, names in keys.items():
        new = settings(extended[name] + (extended.get('cddawnr', []) if name == 'cddawn' else []), names)
        old = settings(published[name], names)
        assert new, name
        assert not new & old, (name, sorted(new & old))
    assert 'oslom' not in extended, "OSLOM's extension is campaign planted-oslom-extended, not this one"
    assert {len(v) for k, v in extended.items()} == {5, 20, 10, 6}


def test_the_oslom_extension_completes_the_product_with_no_setting_run_twice(tmp_path) -> None:
    """OSLOM's extension, pooled with `pall_oslom_*`, gives the 5 x 7 product, each setting once."""
    configs = _configs('planted-oslom-extended', ROW, tmp_path / 'poxt')
    assert set(configs) == {'oslom', 'oslomc'}

    def pairs(config: dict) -> list[tuple]:
        return [(s['threshold'], s['coverage']) for s in expand_grid(config['grid'], 'x')]

    new = pairs(configs['oslom']) + pairs(configs['oslomc'])
    published = {(t, c) for t in generator.OSLOM_GRID['threshold'] for c in generator.OSLOM_GRID['coverage']}
    full = {(t, c)
            for t in (*generator.OSLOM_GRID['threshold'], *generator.OSLOM_THRESHOLD_EXTENSION)
            for c in (*generator.OSLOM_GRID['coverage'], *generator.OSLOM_COVERAGE_EXTENSION)}
    assert len(new) == len(set(new)) == 20
    assert not set(new) & published
    assert set(new) | published == full
    assert all(c['method'] == 'oslom' and c['grid']['werw_arm'] == [{'werw': 'none'}] and c['n_seeds'] == 5
               for c in configs.values())
    written = generator.build('planted-oslom-extended', [ROW], tmp_path / 'written')
    assert all(run.startswith('runs/poxt_') for _, run in written)


def test_the_threshold_continuation_adds_whole_rows_above_the_pooled_grid(tmp_path) -> None:
    """OSLOM's thresholds past the extension's top, 0.4, at every coverage complete the product, each once."""
    configs = _configs('planted-oslom-threshold', ROW, tmp_path / 'poth')
    assert set(configs) == {'oslom'}
    new = [(s['threshold'], s['coverage']) for s in expand_grid(configs['oslom']['grid'], 'x')]
    thresholds = (*generator.OSLOM_GRID['threshold'], *generator.OSLOM_THRESHOLD_EXTENSION)
    coverages = (*generator.OSLOM_GRID['coverage'], *generator.OSLOM_COVERAGE_EXTENSION)
    pooled = {(t, c) for t in thresholds for c in coverages}
    assert min(generator.OSLOM_THRESHOLD_CONTINUATION) > max(thresholds)
    assert max(generator.OSLOM_THRESHOLD_CONTINUATION) < 1, 'at 1 the significance test passes every node'
    assert len(new) == len(set(new)) == len(generator.OSLOM_THRESHOLD_CONTINUATION) * len(coverages)
    assert not set(new) & pooled
    assert {c for _, c in new} == set(coverages)
    config = configs['oslom']
    assert config['method'] == 'oslom'
    assert config['grid']['werw_arm'] == [{'werw': 'none'}]
    assert config['n_seeds'] == 5
    assert config['max_tasks'] == len(new)
    written = generator.build('planted-oslom-threshold', [ROW], tmp_path / 'written')
    assert [run for _, run in written] == [f"runs/poth_oslom_{ROW['stem']}"]


def test_the_top_continuation_completes_the_product_past_both_tops(tmp_path) -> None:
    """OSLOM's settings past threshold 0.95 and coverage 0.95 complete the product, each setting once."""
    configs = _configs('planted-oslom-top', ROW, tmp_path / 'potp')
    assert set(configs) == {'oslom', 'oslomc'}
    new = [(s['threshold'], s['coverage']) for name in ('oslom', 'oslomc')
           for s in expand_grid(configs[name]['grid'], 'x')]
    thresholds = (*generator.OSLOM_GRID['threshold'], *generator.OSLOM_THRESHOLD_EXTENSION,
                  *generator.OSLOM_THRESHOLD_CONTINUATION)
    coverages = (*generator.OSLOM_GRID['coverage'], *generator.OSLOM_COVERAGE_EXTENSION)
    pooled = {(t, c) for t in thresholds for c in coverages}
    assert min(generator.OSLOM_THRESHOLD_TOP) > max(thresholds)
    assert max(generator.OSLOM_THRESHOLD_TOP) < 1, 'at 1 the significance test passes every node'
    assert generator.OSLOM_COVERAGE_TOP == [1.0], "OSLOM's -cp is bounded by 1, inclusive"
    full = {(t, c) for t in (*thresholds, *generator.OSLOM_THRESHOLD_TOP)
            for c in (*coverages, *generator.OSLOM_COVERAGE_TOP)}
    assert len(new) == len(set(new))
    assert not set(new) & pooled
    assert set(new) | pooled == full
    for config in configs.values():
        assert config['method'] == 'oslom'
        assert config['grid']['werw_arm'] == [{'werw': 'none'}]
        assert config['n_seeds'] == 5
    written = generator.build('planted-oslom-top', [ROW], tmp_path / 'written')
    assert sorted(run for _, run in written) == [f"runs/potp_oslom_{ROW['stem']}", f"runs/potp_oslomc_{ROW['stem']}"]


def test_the_weighted_extension_is_the_c1_baseline_at_more_resolutions(tmp_path) -> None:
    configs = _configs('weighted-extended', WEIGHTED_ROW, tmp_path)
    assert set(configs) == {'leiden'}
    grid = configs['leiden']['grid']
    assert grid['weight_arm'] == generator.WEIGHT_ARMS
    assert grid['resolution'] == generator.LEIDEN_EXTENSION['resolution']
    assert configs['leiden']['n_seeds'] == generator.SEEDS['weighted-battery']
    with pytest.raises(ValueError, match='not weighted'):
        generator.build('weighted-extended', [ROW], tmp_path / 'unweighted')


def test_the_scaled_extension_runs_only_resolutions_neither_earlier_grid_holds(tmp_path) -> None:
    """Above the scaled grid run the 1,000-node extension's resolutions, and below it the gap, both times n / 1,000."""
    for n_nodes, leiden, ego in (
            (10_000, [3.0, 4.0, 25.0, 30.0, 40.0, 60.0, 80.0], [2.0, 3.0, 4.0, 20.0, 25.0, 30.0, 40.0, 60.0]),
            (50_000, [10.0, 15.0, 20.0, 125.0, 150.0, 200.0, 300.0, 400.0],
             [10.0, 15.0, 20.0, 100.0, 125.0, 150.0, 200.0, 300.0])):
        large = {**ROW, 'stem': f'lfr{n_nodes // 1000}k_lfr_mu30_on1000_om2', 'n_nodes': n_nodes}
        configs = _configs('planted-scaled-extended', large, tmp_path / str(n_nodes))
        scaled = _configs('planted-scaled', large, tmp_path / f's{n_nodes}')
        assert configs['leiden']['grid']['resolution'] == leiden
        assert configs['egosplit']['grid']['resolution'] == ego
        for name, published in (('leiden', generator.LEIDEN_GRID), ('egosplit', generator.EGO_GRID)):
            new = set(configs[name]['grid']['resolution'])
            assert not new & set(published['resolution'])
            assert not new & set(scaled[name]['grid']['resolution'])
        assert {k: v for k, v in configs['egosplit']['grid'].items() if k != 'resolution'} == {
            k: v for k, v in generator.EGO_GRID.items() if k != 'resolution'}
    written = generator.build('planted-scaled-extended', [{**large, 'n_nodes': 50_000}], tmp_path / 'p')
    assert all(run.startswith('runs/psxt_') for _, run in written)
    with pytest.raises(ValueError, match='planted-extended'):
        generator.build('planted-scaled-extended', [ROW], tmp_path / 'small')


def test_the_10k_continuation_adds_only_values_above_each_pooled_top(tmp_path) -> None:
    """OSLOM's threshold past 0.2 and ego-splitting's resolution past 60, at 10,000 nodes only."""
    large = {**ROW, 'stem': 'lfr10k_lfr_mu30_on1000_om2', 'n_nodes': 10_000}
    configs = _configs('planted-scaled-edges', large, tmp_path / 'edges')
    assert set(configs) == {'oslom', 'egosplit'}
    oslom = configs['oslom']['grid']
    assert min(oslom['threshold']) > max(generator.OSLOM_GRID['threshold'])
    assert oslom['threshold'] == [0.4, 0.6, 0.8]
    assert set(oslom['threshold']) - {0.4} <= set(generator.OSLOM_THRESHOLD_CONTINUATION)
    assert oslom['coverage'] == generator.OSLOM_GRID['coverage']
    assert oslom['werw_arm'] == [{'werw': 'none'}]
    assert configs['oslom']['max_tasks'] == len(oslom['threshold']) * len(oslom['coverage'])
    pooled = {*generator.EGO_GRID['resolution'],
              *_configs('planted-scaled', large, tmp_path / 's')['egosplit']['grid']['resolution'],
              *_configs('planted-scaled-extended', large, tmp_path / 'x')['egosplit']['grid']['resolution']}
    ego = configs['egosplit']['grid']
    assert min(ego['resolution']) > max(pooled)
    assert ego['resolution'] == [10 * r for r in generator.EGO_TOP_CONTINUATION['resolution']]
    assert {k: v for k, v in ego.items() if k != 'resolution'} == {
        k: v for k, v in generator.EGO_GRID.items() if k != 'resolution'}
    assert all(c['n_seeds'] == 5 for c in configs.values())
    written = generator.build('planted-scaled-edges', [large], tmp_path / 'written')
    assert sorted(run for _, run in written) == [f'runs/psed_{name}_{large["stem"]}' for name in ('egosplit', 'oslom')]
    for n_nodes in (1_000, 50_000):
        with pytest.raises(ValueError, match='10,000-node suite only'):
            generator.build('planted-scaled-edges', [{**large, 'n_nodes': n_nodes}], tmp_path / str(n_nodes))


def test_the_oslom_grid_campaign_is_the_published_grid_less_the_default(tmp_path) -> None:
    """For 50,000 nodes: pooled with `oslomdef`, every published setting exactly once."""
    configs = _configs('planted-oslom-grid', ROW, tmp_path / 'rest')
    written = generator.build('planted-all', [ROW], tmp_path / 'd', oslom_grid='default')
    oslomdef = next(yaml.safe_load(path.read_text()) for path, _ in written if path.name.startswith('oslomdef_'))

    def pairs(config: dict) -> list[tuple]:
        return [(s['threshold'], s['coverage']) for s in expand_grid(config['grid'], 'x')]

    rest = pairs(configs['oslom']) + pairs(configs['oslomt'])
    published = {(t, c) for t in generator.OSLOM_GRID['threshold'] for c in generator.OSLOM_GRID['coverage']}
    assert len(rest) == len(set(rest)) == 14
    assert set(rest) | set(pairs(oslomdef)) == published
    assert not set(rest) & set(pairs(oslomdef))
    assert all(c['method'] == 'oslom' and c['grid']['werw_arm'] == oslomdef['grid']['werw_arm'] for c in configs.values())


def test_the_two_families_run_at_one_seed_on_their_full_grids(tmp_path) -> None:
    """CPMd and link communities run every setting the matched protocol could select, at one seed.

    Both are deterministic, so one seed is the whole protocol. CPMd's rule-based default, the no-giant k, sits beside
    the fixed k and is marked by `k` = 0, and link communities' default, the density cut, is factor 1 of the relative
    cuts.
    """
    configs = _configs('planted-families', ROW, tmp_path)
    assert set(configs) == {'cpmd', 'linkcomm'}
    assert {config['method'] for config in configs.values()} == {'cpmd', 'link_communities'}
    assert all(config['n_seeds'] == 1 for config in configs.values())
    cpmd = [flatten_arms(c) for c in expand_grid(configs['cpmd']['grid'], 'x')]
    assert sorted(c['k'] for c in cpmd if c['k_rule'] == 'fixed') == list(range(3, 21))
    assert [c['k'] for c in cpmd if c['k_rule'] == 'no-giant'] == [0]
    assert all({'k', 'k_rule'} <= set(c) for c in cpmd)
    links = [flatten_arms(c) for c in expand_grid(configs['linkcomm']['grid'], 'x')]
    factors = [c['factor'] for c in links]
    assert factors == sorted(set(factors))
    assert 1.0 in factors
    assert factors[0] < 1.0 < factors[-1]
    assert all(c['cut'] == 'relative' and c['dirweight'] == 0.5 for c in links)
    assert configs['cpmd']['max_tasks'] == 1
    assert configs['linkcomm']['max_tasks'] == -(-len(links) // generator.PER_TASK['link_communities'])


def test_the_two_families_run_on_the_real_graphs_without_an_index(tmp_path) -> None:
    written = generator.build('realdata-families', generator.REALDATA_GRAPHS, tmp_path)
    assert len(written) == 2 * len(generator.REALDATA_GRAPHS)
    assert all(run_dir.startswith('runs/rfam_') for _, run_dir in written)


def test_the_two_families_have_detectors() -> None:
    from coverchecks.cluster.methods import DETECTORS  # noqa: PLC0415

    assert {'cpmd', 'link_communities'} <= set(DETECTORS)


def test_coda_runs_at_five_seeds_on_k_relative_to_the_graph_with_its_default_beside(tmp_path) -> None:
    """CoDA runs the five seeds every seeded method has on these suites.

    K is the node count over 15 divisors from 200 to 10, and the stock driver's fixed K of 100, the documented default,
    sits beside them.
    """
    configs = _configs('planted-coda', ROW, tmp_path)
    assert configs['coda']['method'] == 'coda'
    assert configs['coda']['n_seeds'] == 5
    arms = [flatten_arms(c) for c in expand_grid(configs['coda']['grid'], 'x')]
    assert all(set(arm) >= {'k_rule', 'divisor', 'k'} for arm in arms)
    divisors = [arm['divisor'] for arm in arms if arm['k_rule'] == 'relative']
    assert len(divisors) == 15
    assert divisors == sorted(divisors, reverse=True)
    assert (divisors[0], divisors[-1]) == (200.0, 10.0)
    assert [arm['k'] for arm in arms if arm['k_rule'] == 'fixed'] == [100]
    assert configs['coda']['max_tasks'] == -(-len(arms) // generator.PER_TASK['coda'])


def test_codas_held_out_selection_is_its_own_sweep_and_only_at_1000_nodes(tmp_path) -> None:
    """The authors' selection is not a setting the protocols choose from, and it costs N^2 K a pass."""
    configs = _configs('planted-coda', ROW, tmp_path)
    assert set(configs) == {'coda', 'codasel'}
    assert [flatten_arms(c)['k_rule'] for c in expand_grid(configs['codasel']['grid'], 'x')] == ['heldout']
    assert configs['codasel']['n_seeds'] == 5
    large = {**ROW, 'stem': 'lfr10k_lfr_mu30_on3000_om2', 'dataset': 'lfr-large:lfr10k_lfr_mu30_on3000_om2',
             'n_nodes': 10_000}
    assert set(_configs('planted-coda', large, tmp_path / 'large')) == {'coda'}
    written = generator.build('realdata-coda', generator.REALDATA_GRAPHS, tmp_path / 'real')
    assert len(written) == len(generator.REALDATA_GRAPHS)
    assert all(run_dir.startswith('runs/rcoda_coda_') for _, run_dir in written)


def test_the_coda_grid_spans_the_planted_counts_at_every_size() -> None:
    """From 5 to 100 at 1,000 nodes, 50 to 1,000 at 10,000 and 250 to 5,000 at 50,000, no K repeated."""
    from coverchecks.methods.coda import relative_k  # noqa: PLC0415

    for n_nodes, planted in ((1_000, (13, 40)), (10_000, (178, 274)), (50_000, (899, 1_372))):
        ks = [relative_k(n_nodes, divisor) for divisor in generator.CODA_DIVISORS]
        assert ks == sorted(set(ks))
        assert ks[0] == n_nodes // 200
        assert ks[-1] == n_nodes // 10
        assert ks[0] < planted[0]
        assert planted[1] < ks[-1]


def _setting_set(config: dict) -> set[tuple]:
    """Return each setting of a config as a hashable tuple of its flattened method parameters."""
    out = set()
    for combination in expand_grid(config['grid'], config['graph_label']):
        flat = flatten_arms(combination)
        out.add(tuple(sorted((k, str(v)) for k, v in flat.items()
                             if k not in ('graph_label', 'combination_id') and not k.endswith('_arm'))))
    return out


def test_the_pooled_grids_are_every_setting_the_directed_comparison_pools(tmp_path) -> None:
    """`planted-undirected` runs each method over its published grid and every continuation, each setting once."""
    published = _configs('planted-all', ROW, tmp_path / 'all')
    pooled = {name: _setting_set(c) for name, c in _configs('planted-undirected', ROW, tmp_path / 'und').items()}
    sweeps = {
        'oslom': [published['oslom'], *generator.build('planted-oslom-extended', [ROW], tmp_path / 'xt'),
                  *generator.build('planted-oslom-threshold', [ROW], tmp_path / 'th'),
                  *generator.build('planted-oslom-top', [ROW], tmp_path / 'tp')],
    }
    expected = set().union(*(_setting_set(c if isinstance(c, dict) else yaml.safe_load(c[0].read_text()))
                             for c in sweeps['oslom']))
    assert pooled['oslom'] == expected
    assert len(expected) == 104
    extended = {path.name.split('_')[0]: yaml.safe_load(path.read_text())
                for path, _ in generator.build('planted-extended', [ROW], tmp_path / 'ext')}
    assert pooled['leiden'] == _setting_set(published['leiden']) | _setting_set(extended['leiden'])
    assert pooled['egosplit'] == _setting_set(published['egosplit']) | _setting_set(extended['egosplit'])
    assert pooled['cddawn'] == (_setting_set(published['cddawn']) | _setting_set(extended['cddawn'])
                                | _setting_set(extended['cddawnr']))
    assert {name: len(s) for name, s in pooled.items()} == {
        'oslom': 104, 'slpa': 18, 'egosplit': 32, 'cddawn': 25, 'cpmd': 19, 'linkcomm': 25, 'coda': 16, 'leiden': 9}


def test_the_undirected_arm_loads_the_projection_and_drops_only_slpas_directional_weighting(tmp_path) -> None:
    configs = _configs('planted-undirected', ROW, tmp_path)
    assert all(c['dataset_options'] == {'projection': 'undirected'} for c in configs.values())
    assert {flatten_arms(c)['use_dlpa_weights'] for c in expand_grid(configs['slpa']['grid'], 'x')} == {False}
    assert {flatten_arms(c)['threshold'] for c in expand_grid(configs['slpa']['grid'], 'x')} == set(
        generator.SLPA_POOLED_THRESHOLDS)
    assert {name: c['n_seeds'] for name, c in configs.items()} == {
        'oslom': 5, 'slpa': 5, 'egosplit': 5, 'cddawn': 5, 'cpmd': 1, 'linkcomm': 1, 'coda': 5, 'leiden': 5}
    with pytest.raises(ValueError, match='1,000-node'):
        generator.build('planted-undirected', [{**ROW, 'n_nodes': 10_000}], tmp_path / 'big')


def test_no_earlier_campaign_writes_dataset_options(tmp_path) -> None:
    for campaign in ('planted-all', 'planted-families', 'planted-coda', 'planted-infomap', 'planted-dcsbm'):
        assert all('dataset_options' not in c for c in _configs(campaign, ROW, tmp_path / campaign).values())
    real = generator.build('realdata-undirected', generator.REALDATA_GRAPHS, tmp_path / 'ru')
    assert all(yaml.safe_load(path.read_text())['dataset_options'] == {'projection': 'undirected'} for path, _ in real)


def test_infomap_runs_its_markov_time_grid_with_one_and_ten_trials(tmp_path) -> None:
    [config] = _configs('planted-infomap', ROW, tmp_path).values()
    assert config['method'] == 'infomap'
    assert config['n_seeds'] == 5
    assert config['keep_covers']
    combos = [flatten_arms(c) for c in expand_grid(config['grid'], 'x')]
    assert len(combos) == 58
    assert {c['num_trials'] for c in combos} == {1, 10}
    times = sorted({c['markov_time'] for c in combos})
    assert times[0] == 0.3
    assert times[-1] == 1.5
    assert 1.0 in times
    assert {(c['markov_time'], c['num_trials']) for c in combos} >= {(1.0, 1)}, 'the documented default'
    # stability by Omega alone, since NMI_max between two shattered covers is quadratic in their communities
    assert config['stability_metrics'] == ['omega']
    assert _configs('planted-undirected', ROW, tmp_path / 'und')['oslom']['stability_metrics'] == ['omega', 'onmi_max']


def test_the_infomap_rerun_is_c29_with_the_published_walk_under_its_own_prefix(tmp_path) -> None:
    """The Infomap rerun keeps the grid, seeds, and slices, and teleports to nodes with the teleportation recorded."""
    [c29] = _configs('planted-infomap', ROW, tmp_path / 'c29').values()
    [c34] = _configs('planted-infomap-nodes', ROW, tmp_path / 'c34').values()
    walk = {'to_nodes': [True], 'recorded_teleportation': [True]}
    assert c34['grid'] == {**c29['grid'], **walk}
    assert all('to_nodes' not in flatten_arms(c) for c in expand_grid(c29['grid'], 'x')), 'the first campaign ran the defaults'
    combos = [flatten_arms(c) for c in expand_grid(c34['grid'], 'x')]
    assert len(combos) == 58
    assert all(c['to_nodes'] is True and c['recorded_teleportation'] is True for c in combos)
    differing = {key for key in c29 if c29[key] != c34[key]}
    assert differing == {'grid'}, 'nothing else changes: seeds, slices, covers, the seed-agreement index'
    planted = generator.build('planted-infomap-nodes', [ROW], tmp_path / 'p')
    real = generator.build('realdata-infomap-nodes', generator.REALDATA_GRAPHS, tmp_path / 'r')
    assert [run_dir for _, run_dir in planted] == ['runs/pinfn_infomap_lfr_mu30_on300_om2']
    assert len(real) == 6
    assert all(run_dir.startswith('runs/rinfn_infomap_') for _, run_dir in real)
    assert 'realdata-infomap-nodes' in generator.REALDATA_CAMPAIGNS


def test_oslom_is_continued_below_its_lowest_pooled_threshold_on_the_real_graphs(tmp_path) -> None:
    """Thresholds below the pooled grid's lowest, at its coverages and the transfer campaign's three depths."""
    [config] = _by_sweep('realdata-oslom-threshold', tmp_path).values()
    combos = [flatten_arms(c) for c in expand_grid(config['grid'], 'x')]
    thresholds = sorted({c['threshold'] for c in combos})
    assert thresholds == generator.REALDATA_OSLOM_LOW_THRESHOLDS
    assert max(thresholds) < min(generator.OSLOM_POOLED_GRID['threshold']), 'only settings the pooled grid lacks'
    assert sorted({c['coverage'] for c in combos}) == sorted(generator.OSLOM_POOLED_GRID['coverage'])
    assert {(c['runs'], c['higher_runs']) for c in combos} == {(3, 3), (10, 50), (20, 50)}
    assert len(combos) == 3 * 8 * 3
    assert config['n_seeds'] == 5
    real = generator.build('realdata-oslom-threshold', generator.REALDATA_GRAPHS, tmp_path / 'r')
    assert [run_dir for _, run_dir in real][:1] == ['runs/rthr_oslomt_email_eu_core']
    assert len(real) == 6
    assert 'dataset_options' not in config, 'the directed graphs; the projections have their own campaign'


def test_the_lower_thresholds_run_on_the_projections_as_on_the_directed_graphs(tmp_path) -> None:
    """The same sweep on the undirected projections, so OSLOM's grid is one on both forms of a graph."""
    directed = _by_sweep('realdata-oslom-threshold', tmp_path / 'd')
    projected = _by_sweep('realdata-undirected-oslom-threshold', tmp_path / 'p')
    assert list(projected) == list(directed)
    for sweep, config in projected.items():
        assert config['dataset_options'] == {'projection': 'undirected'}
        same = {key: value for key, value in config.items() if key != 'dataset_options'}
        assert same == directed[sweep], sweep
    real = generator.build('realdata-undirected-oslom-threshold', generator.REALDATA_GRAPHS, tmp_path / 'r')
    assert [run_dir for _, run_dir in real] == [
        run_dir.replace('runs/rthr_', 'runs/rundt_')
        for _, run_dir in generator.build('realdata-oslom-threshold', generator.REALDATA_GRAPHS, tmp_path / 'q')]
    assert len(real) == 6


def test_the_unit_weight_arm_runs_the_transfer_studys_settings_beside_its_control(tmp_path) -> None:
    """The WERW-Kpath study's 15 settings, unweighted and on unit weights."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location('make_oslom_configs', 'scripts/make_oslom_configs.py')
    assert spec is not None
    assert spec.loader is not None
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    [config] = _configs('planted-unit-weights', ROW, tmp_path).values()
    assert config['method'] == 'oslom'
    assert config['n_seeds'] == 5, "the study's seeds"
    assert config['random_seed_base'] == 42
    assert config['keep_covers']
    combos = [flatten_arms(c) for c in expand_grid(config['grid'], 'x')]
    assert len(combos) == 30
    assert {(c['threshold'], c['coverage']) for c in combos} == {(t, cp) for t in study.THRESHOLDS
                                                                 for cp in study.COVERAGES}
    assert sorted({c['weights'] for c in combos}) == ['constant', 'none']
    assert all('runs' not in c and 'higher_runs' not in c for c in combos), "OSLOM's default depth, as the study ran"
    assert all('werw' not in c for c in combos), 'a weight mode and a pre-weighting arm are refused together'
    assert config['max_tasks'] == 30, 'one combination a slice'
    [(_, run_dir)] = generator.build('planted-unit-weights', [ROW], tmp_path / 'p')
    assert run_dir == 'runs/puw_oslom_lfr_mu30_on300_om2'
    with pytest.raises(ValueError, match='unweighted'):
        generator.build('planted-unit-weights', [WEIGHTED_ROW], tmp_path / 'w')


def test_the_dcsbm_control_runs_flat_and_nested_at_five_seeds(tmp_path) -> None:
    [config] = _configs('planted-dcsbm', ROW, tmp_path).values()
    assert config['method'] == 'dcsbm'
    assert config['n_seeds'] == 5
    assert config['keep_covers']
    assert config['max_tasks'] == 2, 'one model a slice'
    assert sorted(flatten_arms(c)['model'] for c in expand_grid(config['grid'], 'x')) == ['flat', 'nested']
    assert config['stability_metrics'] == ['omega']
    real = generator.build('realdata-dcsbm', generator.REALDATA_GRAPHS, tmp_path / 'real')
    assert len(real) == len(generator.REALDATA_GRAPHS) == 6
    assert all(run_dir.startswith('runs/rdcs_dcsbm_') for _, run_dir in real)


def test_the_sparse_suite_runs_every_method_over_the_grid_the_comparison_selects_from(tmp_path) -> None:
    """Each method runs its directed comparison grid on the sparse suite, both controls as the comparison reads them."""
    row = {**ROW, 'stem': 'deg5_lfr_mu30_on300_om2', 'dataset': 'lfr:deg5_lfr_mu30_on300_om2'}
    sparse = _configs('planted-sparse', row, tmp_path / 'sparse')
    undirected = _configs('planted-undirected', ROW, tmp_path / 'und')
    assert {name: _settings(c) for name, c in sparse.items()} == {
        'oslom': 104, 'slpa': 36, 'egosplit': 32, 'cddawn': 25, 'cpmd': 19, 'linkcomm': 25, 'coda': 16, 'leiden': 9,
        'infomap': 58, 'dcsbm': 2}
    # the projection's pooled grids, with SLPA's direction-aware weighting restored, as the directed comparison runs it
    for name in ('oslom', 'egosplit', 'cddawn', 'cpmd', 'linkcomm', 'coda', 'leiden'):
        assert _setting_set(sparse[name]) == _setting_set(undirected[name]), name
    assert {flatten_arms(c)['use_dlpa_weights'] for c in expand_grid(sparse['slpa']['grid'], 'x')} == {False, True}
    [c34] = _configs('planted-infomap-nodes', ROW, tmp_path / 'c34').values()
    [c32] = _configs('planted-dcsbm', ROW, tmp_path / 'c32').values()
    assert sparse['infomap']['grid'] == c34['grid'], 'the walk the comparison reads'
    assert sparse['dcsbm']['grid'] == c32['grid']
    assert {name: c['n_seeds'] for name, c in sparse.items()} == {
        **dict.fromkeys(sparse, 5), 'cpmd': 1, 'linkcomm': 1}
    assert {name for name, c in sparse.items() if c['stability_metrics'] == ['omega']} == {'infomap', 'dcsbm'}
    assert all(c['stability_metrics'] == ['omega', 'onmi_max'] for name, c in sparse.items()
               if name not in ('infomap', 'dcsbm'))
    assert all('dataset_options' not in c for c in sparse.values()), 'the directed graphs, as generated'
    written = generator.build('planted-sparse', [row], tmp_path / 'runs')
    assert all(run_dir.startswith('runs/psp_') for _, run_dir in written)
    with pytest.raises(ValueError, match='1,000-node'):
        generator.build('planted-sparse', [{**row, 'n_nodes': 10_000}], tmp_path / 'big')


def test_the_further_subsamples_run_each_method_over_the_grid_it_chose_from_on_the_five(tmp_path) -> None:
    """Each method's one sweep on a further subsample is the grid it ran on the first five subsamples.

    That grid is pooled across the seven real-data campaigns, with the same seeds and stability indices, and holds
    each setting once.
    """
    written = generator.build('realdata-subsamples', generator.SUBSAMPLE_GRAPHS[:1], tmp_path / 'c39')
    new = {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in written}
    five = {}
    for campaign in ('realdata-transfer', 'realdata-extended', 'realdata-oslom-threshold', 'realdata-families',
                     'realdata-coda', 'realdata-infomap-nodes', 'realdata-dcsbm'):
        done = generator.build(campaign, generator.REALDATA_GRAPHS[1:2], tmp_path / campaign)  # wikitopcats_sub00
        five[campaign] = {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in done}
    pooled = {
        'oslom': [('realdata-transfer', 'oslom'), ('realdata-extended', 'oslom'), ('realdata-extended', 'oslomc'),
                  ('realdata-oslom-threshold', 'oslomt')],
        'slparaw': [('realdata-transfer', 'slparaw'), ('realdata-extended', 'slparaw')],
        'leiden': [('realdata-transfer', 'leiden'), ('realdata-extended', 'leiden')],
        'egosplit': [('realdata-transfer', 'egosplit'), ('realdata-extended', 'egosplit')],
        'cddawn': [('realdata-transfer', 'cddawn'), ('realdata-extended', 'cddawn'), ('realdata-extended', 'cddawnr')],
        'cpmd': [('realdata-families', 'cpmd')], 'linkcomm': [('realdata-families', 'linkcomm')],
        'coda': [('realdata-coda', 'coda')], 'infomap': [('realdata-infomap-nodes', 'infomap')],
        'dcsbm': [('realdata-dcsbm', 'dcsbm')],
    }
    assert set(new) == set(pooled)
    for name, sources in pooled.items():
        parts = [_setting_set(five[campaign][sweep]) for campaign, sweep in sources]
        assert sum(len(part) for part in parts) == len(set().union(*parts)), f'{name}: a setting ran twice on the five'
        assert _setting_set(new[name]) == set().union(*parts), name
        assert _settings(new[name]) == len(set().union(*parts)), f'{name}: each setting once'
        assert new[name]['n_seeds'] == five[sources[0][0]][sources[0][1]]['n_seeds'], name
        assert new[name]['stability_metrics'] == five[sources[0][0]][sources[0][1]]['stability_metrics'], name
    assert {name: _settings(c) for name, c in new.items()} == {
        'oslom': 384, 'slparaw': 36, 'leiden': 9, 'egosplit': 32, 'cddawn': 25, 'cpmd': 19, 'linkcomm': 25, 'coda': 16,
        'infomap': 58, 'dcsbm': 2}
    assert all(c['keep_covers'] and 'dataset_options' not in c for c in new.values()), 'directed, covers kept'
    assert all(run_dir.startswith('runs/rsx_') for _, run_dir in written)
    assert [g['dataset'] for g in generator.SUBSAMPLE_GRAPHS] == [f'wikitopcats:ext{i:02d}' for i in range(20)]
    assert not {g['dataset'] for g in generator.SUBSAMPLE_GRAPHS} & {g['dataset'] for g in generator.REALDATA_GRAPHS}



def test_the_further_subsamples_projections_run_each_method_over_the_grid_it_chose_from_on_the_five(tmp_path) -> None:
    """Each method's one sweep on a further subsample's projection is its grid on the five's.

    That grid is pooled across the three projection campaigns, with the same seeds, stability indices, and projection,
    and holds each setting once.
    """
    written = generator.build('realdata-subsamples-undirected', generator.SUBSAMPLE_GRAPHS[:1], tmp_path / 'c40')
    new = {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in written}
    five = {}
    for campaign in ('realdata-undirected', 'realdata-undirected-extended', 'realdata-undirected-oslom-threshold'):
        done = generator.build(campaign, generator.REALDATA_GRAPHS[1:2], tmp_path / campaign)  # wikitopcats_sub00
        five[campaign] = {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in done}
    pooled = {
        'oslom': [('realdata-undirected', 'oslom'), ('realdata-undirected-extended', 'oslom'),
                  ('realdata-undirected-extended', 'oslomc'), ('realdata-undirected-oslom-threshold', 'oslomt')],
        'slparaw': [('realdata-undirected', 'slparaw'), ('realdata-undirected-extended', 'slparaw')],
        'leiden': [('realdata-undirected', 'leiden'), ('realdata-undirected-extended', 'leiden')],
        'egosplit': [('realdata-undirected', 'egosplit'), ('realdata-undirected-extended', 'egosplit')],
        'cddawn': [('realdata-undirected', 'cddawn'), ('realdata-undirected-extended', 'cddawn'),
                   ('realdata-undirected-extended', 'cddawnr')],
        'cpmd': [('realdata-undirected', 'cpmd')], 'linkcomm': [('realdata-undirected', 'linkcomm')],
        'coda': [('realdata-undirected', 'coda')],
    }
    assert set(new) == set(pooled)
    for name, sources in pooled.items():
        parts = [_setting_set(five[campaign][sweep]) for campaign, sweep in sources]
        assert sum(len(part) for part in parts) == len(set().union(*parts)), f'{name}: a setting ran twice on the five'
        assert _setting_set(new[name]) == set().union(*parts), name
        assert _settings(new[name]) == len(set().union(*parts)), f'{name}: each setting once'
        first = five[sources[0][0]][sources[0][1]]
        for key in ('n_seeds', 'stability_metrics', 'dataset_options', 'keep_covers'):
            assert new[name].get(key) == first.get(key), (name, key)
    assert {name: _settings(c) for name, c in new.items()} == {
        'oslom': 384, 'slparaw': 18, 'leiden': 9, 'egosplit': 32, 'cddawn': 25, 'cpmd': 19, 'linkcomm': 25, 'coda': 16}
    assert all(c['keep_covers'] and c['dataset_options'] == {'projection': 'undirected'} for c in new.values())
    assert all(run_dir.startswith('runs/rsxu_') for _, run_dir in written)

def test_the_weighted_methods_cross_none_and_real_weights_at_twenty_seeds(tmp_path) -> None:
    configs = _configs('weighted-methods', WEIGHTED_ROW, tmp_path)
    assert set(configs) == {'egosplit', 'cddawn'}
    for config in configs.values():
        modes = {flatten_arms(c)['weights'] for c in expand_grid(config['grid'], 'x')}
        assert modes == {'none', 'real'}
        assert config['n_seeds'] == 20
    assert _settings(configs['egosplit']) == 32 * 2
    assert _settings(configs['cddawn']) == 25 * 2
    with pytest.raises(ValueError, match='not weighted'):
        generator.build('weighted-methods', [ROW], tmp_path / 'plain')


def test_the_new_detectors_are_registered() -> None:
    from coverchecks.cluster.methods import DETECTORS  # noqa: PLC0415

    assert 'infomap' in DETECTORS
    assert 'dcsbm' in DETECTORS
    for campaign in ('planted-undirected', 'planted-infomap', 'planted-infomap-nodes', 'planted-dcsbm',
                     'weighted-methods'):
        weighted = campaign == 'weighted-methods'
        assert all(method in DETECTORS or method == 'slpa'
                   for _, method, _ in generator._sweeps(campaign, weighted=weighted))  # noqa: SLF001


def _by_sweep(campaign: str, tmp_path: Path) -> dict[str, dict]:
    """Return one real graph's configs of a campaign by sweep name (email-Eu-core stands for the six)."""
    written = generator.build(campaign, generator.REALDATA_GRAPHS[:1], tmp_path / campaign)
    return {path.name.split('_')[0]: yaml.safe_load(path.read_text()) for path, _ in written}


@pytest.mark.parametrize(('base', 'extension', 'prefix'), [
    ('realdata-transfer', 'realdata-extended', 'runs/rext_'),
    ('realdata-undirected', 'realdata-undirected-extended', 'runs/rundx_'),
])
def test_the_real_graph_extension_completes_each_pooled_grid_with_no_setting_run_twice(
        tmp_path, base: str, extension: str, prefix: str) -> None:
    """Pooled with its base campaign's sweeps, each real-graph grid is the planted comparison's, each setting once."""
    old, new = _by_sweep(base, tmp_path), _by_sweep(extension, tmp_path)
    assert set(new) == {'oslom', 'oslomc', 'slparaw', 'leiden', 'egosplit', 'cddawn', 'cddawnr'}
    pooled = {
        'oslom': (('oslom',), ('oslom', 'oslomc')), 'slparaw': (('slparaw',), ('slparaw',)),
        'leiden': (('leiden',), ('leiden',)), 'egosplit': (('egosplit',), ('egosplit',)),
        'cddawn': (('cddawn',), ('cddawn', 'cddawnr')),
    }
    sizes = {}
    for method, (before, after) in pooled.items():
        held = set().union(*(_setting_set(old[name]) for name in before))
        added = [_setting_set(new[name]) for name in after]
        assert sum(len(s) for s in added) == len(set().union(*added)), f'{method}: a setting in two extension sweeps'
        assert not held & set().union(*added), f'{method}: a setting {base} already ran'
        sizes[method] = len(held | set().union(*added))
    directed = base == 'realdata-transfer'
    # OSLOM: the 13 x 8 pooled product at the transfer campaign's three depths; SLPA: the nine pooled thresholds at
    # two budgets, with and, on the directed graphs only, without the direction-aware weighting; the rest as
    # `planted-undirected` pools
    assert sizes == {'oslom': 104 * 3, 'slparaw': 9 * 2 * (2 if directed else 1), 'leiden': 9, 'egosplit': 32,
                     'cddawn': 25}

    def axis(names: tuple[str, ...], configs: dict[str, dict], key: str) -> set:
        return {flatten_arms(c)[key] for name in names for c in expand_grid(configs[name]['grid'], 'x')}

    both = lambda method, key: axis(pooled[method][0], old, key) | axis(pooled[method][1], new, key)  # noqa: E731
    assert both('oslom', 'threshold') == set(generator.OSLOM_POOLED_GRID['threshold'])
    assert both('oslom', 'coverage') == set(generator.OSLOM_POOLED_GRID['coverage'])
    assert both('leiden', 'resolution') == set(generator.LEIDEN_POOLED_GRID['resolution'])
    assert both('egosplit', 'resolution') == set(generator.EGO_POOLED_GRID['resolution'])
    assert both('slparaw', 'threshold') == set(generator.SLPA_POOLED_THRESHOLDS)
    assert {(arm['rho0'], arm['theta0']) for arm in generator.CD_DAWN_POOLED_ARMS} == {
        (flatten_arms(c)['rho0'], flatten_arms(c)['theta0'])
        for configs, names in ((old, pooled['cddawn'][0]), (new, pooled['cddawn'][1]))
        for name in names for c in expand_grid(configs[name]['grid'], 'x')}
    depths = {(d['runs'], d['higher_runs']) for name in ('oslom', 'oslomc') for d in new[name]['grid']['depth_arm']}
    assert depths == {(3, 3), (10, 50), (20, 50)}
    assert all(c['n_seeds'] == 5 and c['keep_covers'] for c in new.values())
    assert all(c.get('dataset_options') == (None if directed else {'projection': 'undirected'}) for c in new.values())

    written = generator.build(extension, generator.REALDATA_GRAPHS, tmp_path / 'all')
    assert len(written) == 7 * len(generator.REALDATA_GRAPHS)
    assert all(run.startswith(prefix) for _, run in written)
    assert {yaml.safe_load(path.read_text())['dataset'] for path, _ in written} == {
        'email-eu-core', *(f'wikitopcats:sub0{i}' for i in range(5))}


def test_the_real_graph_extension_never_shares_a_run_directory_with_the_sweeps_it_is_pooled_with(tmp_path) -> None:
    runs = {campaign: {run for _, run in generator.build(campaign, generator.REALDATA_GRAPHS, tmp_path / campaign)}
            for campaign in ('realdata-transfer', 'realdata-undirected', 'realdata-extended',
                             'realdata-undirected-extended')}
    assert sum(len(r) for r in runs.values()) == len(set().union(*runs.values()))
