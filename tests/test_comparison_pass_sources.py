"""Tests for the contracts of the accessors and tables behind the comparison paper's later sections."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import cast

import pytest

from coverchecks.report import sources
from coverchecks.report.common import METHOD_ORDER
from coverchecks.report.comparison.tables import comparison_tables

_OVERLAPPING = tuple(method for method in sources.COMPARISON_METHODS if method != sources.BASELINE)
_THOUSAND = sources.HOLM_BANDS['1,000 nodes']
_LEVEL = 0.05


# --- Holm's correction and the registry of families (comparison paper, Section 3.3) -----------------------------------

def test_holm_adjustment_is_the_step_down_procedure() -> None:
    """The i-th smallest of m p-values is multiplied by m - i + 1, made monotone, and capped at one, in input order."""
    assert sources.holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert sources.holm_adjust([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert sources.holm_adjust([0.02]) == [0.02], 'a family of one is not corrected'
    assert sources.holm_adjust([]) == []


def test_every_family_is_corrected_within_itself_and_never_across() -> None:
    """Each family's corrected p-values are Holm's over its own raw ones, so no test is counted in two families' sizes."""
    families = sources.test_families()
    for name, family in families.items():
        tests = list(family.values())
        assert {test.family for test in tests} == {name}
        assert [test.key for test in tests] == list(family)
        raw = [test.p_value for test in tests]
        assert [test.p_holm for test in tests] == pytest.approx(sources.holm_adjust(raw))
        assert all(test.p_holm >= test.p_value for test in tests), 'the correction only raises a p-value'


def test_the_registry_holds_the_families_and_tests_the_paper_counts() -> None:
    """The registry holds 37 families and 945 tests (comparison paper, Section 10.4), the sparse suite amongst them."""
    families = sources.test_families()
    assert (len(families), sum(len(family) for family in families.values())) == (37, 945)
    assert 'lfr-sparse' in _THOUSAND
    assert len(_THOUSAND) == 6


def test_a_comparison_with_a_partition_is_one_test_per_method_and_suite() -> None:
    """The seven overlapping methods on every suite of one size form one family (comparison paper, Section 3.3)."""
    family = sources.versus_family()
    assert set(family) == {(method, suite) for method in _OVERLAPPING for suite in _THOUSAND}
    larger = sources.versus_family(band='larger sizes')
    assert {suite for _, suite in larger} == set(sources.HOLM_BANDS['larger sizes'])
    for control in sources.SECOND_BASELINES:
        assert set(sources.versus_family(control)) == set(family), control


def test_a_family_under_another_index_is_the_same_comparison_corrected_on_its_own() -> None:
    """The NMI family holds the Omega family's tests, scored under NMI (comparison paper, Section 5.4).

    It is corrected within itself, never pooled with the Omega family, and named by its index.
    """
    omega, onmi = sources.versus_family(), sources.versus_family(index='onmi')
    assert set(onmi) == set(omega)
    tests = list(onmi.values())
    assert [test.p_holm for test in tests] == pytest.approx(sources.holm_adjust([test.p_value for test in tests]))
    assert {test.family for test in tests} == {next(iter(omega.values())).family.replace('overlapping', 'overlapping, onmi')}
    assert all(test.family.endswith(', onmi') for test in tests)


def test_the_other_families_are_keyed_as_their_statements_read() -> None:
    """The remaining families are keyed by the quantities their tests compare.

    Controls are keyed by suite, margins by method and mixing value, the two leaders' and the collapsed covers' tests by
    suite, and the two projection families by method.
    """
    controls = sources.control_family()
    assert {control for control, _ in controls} == set(sources.SECOND_BASELINES)
    assert {suite for _, suite in controls} == {*_THOUSAND, *sources.HOLM_BANDS['larger sizes']}
    mixing = sources.mixing_family('lfr-om2')
    assert {method for method, _ in mixing} == set(_OVERLAPPING)
    assert len({mu for _, mu in mixing}) * len(_OVERLAPPING) == len(mixing)
    leaders = sources.leaders_family()
    assert len(leaders) == 5, 'Section 5.9 states five tests of OSLOM against ego-splitting'
    assert {suite for suite, _, _ in leaders} == set(sources.HOLM_BANDS['larger sizes'])
    collapsed = sources.collapse_family()
    assert {suite for _, suite in collapsed} == set(sources.HOLM_BANDS['larger sizes'])
    assert len({method for method, _ in collapsed}) == 3, 'the three leading methods'
    assert set(sources.projected_family()) == {(method,) for method in _OVERLAPPING}
    assert set(sources.projection_family()) == {(method,) for method in sources.COMPARISON_METHODS}


def test_a_reversal_is_a_test_that_only_the_correction_makes_non_significant() -> None:
    """`holm_reversals` lists exactly the tests below the level before the correction and not after."""
    reversals = sources.holm_reversals(_LEVEL)
    assert reversals, 'the correction changes some verdicts, which Section 3.3 and the pins record'
    assert all(test.p_value < _LEVEL <= test.p_holm for test in reversals)
    everything = [test for family in sources.test_families().values() for test in family.values()]
    assert len(reversals) == sum(test.p_value < _LEVEL <= test.p_holm for test in everything)
    assert len(reversals) == 8  # the reversals the comparison paper reports
    assert sources.holm_reversals(0.0) == []


# --- the planted suites' graphs and grids (comparison paper, Sections 3.2, 4.3, and 5.6) ------------------------------

@pytest.mark.parametrize('suite', ['lfr-om2', 'lfr-sparse'])
def test_a_suite_s_density_is_read_over_every_realisation(suite: str) -> None:
    """Arcs per node, and the realized mixing at each requested value, range over the graphs of all ten realizations."""
    graphs = sources.suite_graphs(suite)
    assert len(graphs) == 360, 'the 36 designs in ten realizations'
    assert len({(graph.stem, graph.realisation) for graph in graphs}) == len(graphs)
    low, high = sources.arcs_per_node(suite)
    density = [graph.n_edges / graph.n_nodes for graph in graphs]
    assert (low, high) == pytest.approx((min(density), max(density)), abs=5e-4)
    for mu in sorted({graph.requested_mu for graph in graphs}):
        least, most = sources.realised_mixing(suite, mu)
        realised = [graph.realised_mu for graph in graphs if graph.requested_mu == mu]
        assert (least, most) == pytest.approx((min(realised), max(realised)), abs=5e-3)


def test_the_sparse_suite_has_a_third_of_the_main_suite_s_arcs() -> None:
    """The two suites differ in density but share parameter sets and realizations (comparison paper, Section 5.6)."""
    sparse, main = sources.arcs_per_node('lfr-sparse'), sources.arcs_per_node('lfr-om2')
    assert sparse[1] < main[0], 'the densest sparse graph is sparser than the sparsest main one'
    design = lambda suite: sorted((g.requested_mu, g.overlap_pct, g.realisation) for g in sources.suite_graphs(suite))  # noqa: E731
    assert design('lfr-sparse') == design('lfr-om2')


def test_the_grids_table_s_source_lists_every_method_once() -> None:
    """`method_grids` lists the eight methods and the two controls (comparison paper, Table 2), each with its grid."""
    grids = sources.method_grids()
    assert set(grids) == {*sources.COMPARISON_METHODS, *sources.SECOND_BASELINES}
    for method, grid in grids.items():
        assert grid.method == method
        assert grid.settings >= 1
        assert grid.seeds >= 1
        swept = dict(grid.parameters)
        assert all(len(values) == len(set(values)) for values in swept.values()), method
        assert grid.settings <= math.prod(len(values) for values in swept.values()) + 1, (
            f'{method}: at most the full product of its swept values, and one fixed default beside it')
        for name, value in grid.default or ():
            # CoDA's default is the binary's fixed K = 100, a setting beside the swept divisors
            if name in swept and len(swept[name]) > 1 and method != 'CoDA':
                assert value in swept[name], f"{method}'s default {name} is one of the values swept"
    assert grids['OSLOM'].settings == 104
    assert grids['SLPA'].settings == 36


def test_coda_s_grid_is_read_from_the_sweeps_that_ran_it() -> None:
    """CoDA's 16 settings are 15 divisors of the node count and the fixed default (comparison paper, Section 4.3)."""
    grid = sources.coda_grid()
    assert len(grid.divisors) + 1 == sources.method_grids()['CoDA'].settings == 16
    assert list(grid.divisors) == sorted(grid.divisors)
    assert (grid.fixed_k, grid.seeds) == (100, 5)
    assert grid.sweeps > 0


def test_a_limiting_edge_is_named_with_the_gain_of_its_last_step() -> None:
    """A grid's edge limits a method where the last step towards it gained more than `EDGE_STEP`."""
    limiting = sources.limiting_edges('lfr-sparse')
    assert limiting, 'CD-DAWN is limited on the sparse suite, as Section 5.6 says'
    for method, graphs in limiting.items():
        for graph, parameters in graphs.items():
            for parameter, (edge, gain) in parameters.items():
                assert edge in {'top', 'bottom'}, (method, graph, parameter)
                assert gain > sources.EDGE_STEP
    clear = sources.at_no_edge('lfr-sparse', 'OSLOM', sources.BASELINE)
    assert clear <= sources.at_no_edge('lfr-sparse', 'OSLOM'), 'adding a method can only remove graphs'
    assert clear <= sources.at_no_edge('lfr-sparse', sources.BASELINE)


# --- recovery of planted overlap by every method (comparison paper, Section 5.5) --------------------------------------

def test_recovery_is_pooled_over_the_overlap_subset_for_every_method() -> None:
    """Each method has one row, in the papers' order, pooled over the 150 graphs with planted overlap at low mixing."""
    rows = sources.recovery_by_method()
    assert [row.method for row in rows] == list(sources.COMPARISON_METHODS)
    for row in rows:
        assert row.graphs == 150, row.method
        assert row.levels == (10.0, 30.0, 50.0), row.method
        assert row.values['detected_overlap_pct'] is not None
        assert 0 <= row.values['detected_overlap_pct'] <= 100
        for key in ('node_precision', 'node_recall', 'membership_precision_overlapping', 'membership_recall_overlapping'):
            assert row.values[key] is None or 0 <= row.values[key] <= 1, (row.method, key)  # ty: ignore[unsupported-operator]
    by_method = {row.method: row.values for row in rows}
    assert by_method[sources.BASELINE]['detected_overlap_pct'] == 0, 'a partition reports no overlap'
    assert by_method[sources.BASELINE]['node_precision'] is None, 'so the precision of its overlap is undefined'
    others = [values['node_precision'] for method, values in by_method.items() if method not in {'OSLOM', sources.BASELINE}]
    assert by_method['OSLOM']['node_precision'] > max(others), "Section 9.1: the precision of OSLOM's overlap set it apart"  # ty: ignore[invalid-argument-type]


def test_the_tables_of_the_pass_order_their_methods_as_the_convention_says() -> None:
    """The comparison paper's Tables 2 and 9 list the methods in the papers' order, and Table 10 ranks them by Omega."""
    bodies: dict[str, str] = {}
    for label in ('tab:grids', 'tab:recovery-methods', 'tab:methods-sparse'):
        assert label in comparison_tables.labels
        bodies[label] = cast('str', comparison_tables[label].emitter())
        assert f'\\label{{{label}}}' in bodies[label]
    # names that no other cell of either table contains, in `METHOD_ORDER`
    names = ('OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN', 'CPMd', 'CoDA')
    assert [name for name in METHOD_ORDER if name in names] == list(names)
    for label in ('tab:grids', 'tab:recovery-methods'):
        rows = bodies[label].split('\\midrule')[1].split('\\bottomrule')[0]
        first = [rows.index(name) for name in names]
        assert first == sorted(first), label
    ranked = [float(line.split('&')[1]) for line in bodies['tab:methods-sparse'].splitlines()
              if line.count('&') == 3 and line.split('&')[1].strip().replace('.', '').isdigit()]
    assert len(ranked) == len(METHOD_ORDER), 'the eight methods and the two controls'
    assert ranked[0] == max(ranked), 'the method with the highest score over the whole suite comes first'


# --- the survey's parameter sets (comparison paper, Section 9.3) ------------------------------------------------------

def test_the_survey_s_cells_cover_six_designs_two_overlap_levels_and_two_indices() -> None:
    """Each of the six designs is read at ten and 50 percent overlap, under Omega and NMI.

    The designs are four membership caps, the sparse suite, and the projection.
    """
    cells = sources.survey_design_cells()
    assert len(cells) == 6 * len(sources.SURVEY_OVERLAPS) * 2
    assert {cell.overlap for cell in cells} == set(sources.SURVEY_OVERLAPS)
    assert {cell.index for cell in cells} == {'omega', 'onmi'}
    assert sum(not cell.directed for cell in cells) == len(sources.SURVEY_OVERLAPS) * 2, 'one undirected design'
    for cell in cells:
        assert set(sources.SURVEY_SHARED) <= set(cell.means), 'the four methods the survey also ran'
        assert cell.graphs > 0


# --- the wiki-topcats subsamples (comparison paper, Section 6) --------------------------------------------------------

def test_scores_by_subsample_cover_the_25_the_first_five_and_the_projections() -> None:
    """Every method has a score on every subsample it was scored on, and the two restrictions cannot be combined."""
    pooled = sources.transfer_by_graph()
    assert {len(scores) for scores in pooled.values()} == {25}
    first = sources.transfer_by_graph(first_five=True)
    assert {len(scores) for scores in first.values()} == {5}
    assert all(set(first[method]) <= set(pooled[method]) for method in first if method in pooled)
    projected = sources.transfer_by_graph(projected=True)
    assert {len(scores) for scores in projected.values()} == {25}
    assert set(projected) <= set(pooled), 'the controls were not run on the projections'
    assert set(next(iter(projected.values()))) == set(next(iter(pooled.values()))), 'the same 25 subsamples'
    with pytest.raises(ValueError):  # noqa: PT011
        sources.transfer_by_graph(first_five=True, projected=True)
    for metric in sources.TRANSFER_METRICS:
        for reading in ('at_selected', 'heldout'):
            assert sources.transfer_by_graph(reading, metric), (reading, metric)


@pytest.mark.parametrize('projected', [False, True])
def test_the_shared_article_readings_describe_the_same_subsamples_on_both_forms(projected: bool) -> None:  # noqa: FBT001
    """Of the 300 pairs of subsamples, 58 share more than four articles, and ten subsamples remain without them."""
    shared = sources.transfer_shared_articles(projected=projected)
    assert (shared['limit'], shared['pairs'], shared['pairs_over_limit']) == (4, 300, 58)
    assert shared['pairs'] == math.comb(25, 2)
    assert len(shared['kept']) == len(set(shared['kept'])) == 10
    assert set(shared['kept']) <= set(next(iter(sources.transfer_by_graph().values())))
    assert shared['largest']['articles'] == 2376
    assert {sources.BASELINE, 'OSLOM', 'link communities'} <= set(shared['methods'])


@pytest.mark.deposit
def test_the_producer_reads_the_shared_articles_on_both_forms_of_the_graphs() -> None:
    """`shared_article_readings` is the producer of both blocks, and the projected one pools `C40_SWEEPS`."""
    spec = importlib.util.spec_from_file_location(
        'compare_wikitopcats', Path(__file__).parent.parent / 'scripts' / 'compare_wikitopcats.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not any(Path(pattern.format(stem=stem)).exists() for pattern in module.C40_SWEEPS.values()
               for stem in module.FURTHER_SUBSAMPLES):
        pytest.skip('the sweeps on the further subsamples are in the deposit, not in runs/')  # ty: ignore[too-many-positional-arguments]
    comparison = sources.run('wikitopcats_comparison.json')
    assert {'c7_shared_articles', 'undirected_shared_articles'} <= set(comparison)
    for block, projected in (('c7_shared_articles', False), ('undirected_shared_articles', True)):
        assert comparison[block] == sources.transfer_shared_articles(projected=projected)
    assert module.further_sweeps('wikitopcats', module.C40_SWEEPS), 'the rsxu_ sweeps are pooled, all or nothing'
