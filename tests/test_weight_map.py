"""The contrast and weights-only suites, where withholding the weights stops helping (comparison paper, Section 7.3)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'analyse_weight_map', Path(__file__).parent.parent / 'scripts' / 'analyse_weight_map.py')
assert _SPEC is not None
assert _SPEC.loader is not None
producer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(producer)


def test_the_producer_reads_both_suites_stems() -> None:
    assert producer.identify('r03_wmu20_lfr_mu60_on300_om2') == {
        'suite': 'map', 'graph': 'wmu20_lfr_mu60_on300_om2', 'mu': 0.6, 'channel': 'power law',
        'communities': '30-100', 'realisation': 3, 'weight_mu': 0.2, 'planted_overlap_pct': 30.0}
    assert producer.identify('wo_nl_w01_lfr_rand_on500_om2') == {
        'suite': 'weight-only', 'graph': 'wo_nl_w01_lfr_rand_on500_om2', 'mu': None, 'channel': 'two-level',
        'communities': '150-300', 'realisation': 0, 'weight_mu': 0.01, 'planted_overlap_pct': 50.0}
    with pytest.raises(ValueError, match='not a weight-map'):
        producer.identify('wlfr_mu30_on0_om2')


def test_every_graph_of_both_suites_ran_both_configurations() -> None:
    for suite, graphs in producer.EXPECTED_GRAPHS.items():
        for method in ('OSLOM', 'Leiden'):
            found = sources.weight_map_graphs(suite, method)
            assert len(found) == graphs, (suite, method)
            assert {g.seeds for g in found} == {5}
    assert len(sources.weight_map_graphs('map', depth='3/3')) == producer.EXPECTED_GRAPHS['map']


def test_the_default_protocol_is_oslom_s_alone() -> None:
    with pytest.raises(ValueError, match='no default protocol for Leiden'):
        sources.weight_map_graphs(method='Leiden', protocol='default')


def test_the_map_s_middle_row_is_the_weighted_suite_s_construction() -> None:
    """The first realization of the contrast suite's row at 2.3 is the weighted suite, graph for graph, at mu <= 0.6."""
    graphs = sources.planted_graphs()
    for mu in (30, 40, 50, 60):
        for on in (0, 100, 300, 500):
            suite, row = graphs[f'wlfr_mu{mu}_on{on}_om2'], graphs[f'wmu30_lfr_mu{mu}_on{on}_om2']
            assert (row.n_edges, row.realised_mu, row.realised_weight_mu, row.weight_contrast) == \
                (suite.n_edges, suite.realised_mu, suite.realised_weight_mu, suite.weight_contrast)


def test_the_suite_above_sits_at_the_row_the_text_names() -> None:
    """Withholding the weights wins wherever the contrast is at most 2.3, the weighted suite's nominal contrast.

    The weighted suite realizes contrasts of 2.2 to 2.5.
    """
    channels = sources.weight_channels()
    assert all(round(c.weight_contrast, 1) in (2.2, 2.3, 2.4, 2.5) for c in channels)
    row = [c for c in sources.weight_map() if c.weight_mu == 0.3]
    assert all(c.gain > 0 for c in row)


def test_the_weights_pay_only_where_the_edges_mix_heavily_and_the_weights_are_clear() -> None:
    """Under every reading the weights lead only at mu >= 0.5 and contrast >= 4, and always at mu = 0.7 above it."""
    cells = {(c.weight_mu, c.mu): c for c in sources.weight_map()}
    readings = [sources.weighted_ahead(), *(sources.weighted_ahead(**r) for r in sources.WEIGHT_MAP_READINGS.values())]
    for ahead in readings:
        assert all(mu >= 0.5 and cells[w, mu].nominal_contrast >= 4 for w, mu in ahead)
        assert {(w, 0.7) for w in (0.05, 0.1, 0.2)} <= ahead


def test_where_the_weights_pay_beyond_the_crossing_the_baseline_is_better_still() -> None:
    """Wherever the weights help OSLOM at mu >= 0.6, the partition baseline beats both of OSLOM's configurations."""
    baseline = {(c.weight_mu, c.mu): c for c in sources.weight_map(method='Leiden')}
    for cell in sources.weight_map():
        if cell.gain < 0 and cell.mu >= 0.6:  # ty: ignore[unsupported-operator]
            other = baseline[cell.weight_mu, cell.mu]
            assert max(other.unweighted, other.weighted) > max(cell.unweighted, cell.weighted)


def test_without_the_weights_nothing_of_a_weight_only_cover_is_found() -> None:
    for method in ('OSLOM', 'Leiden'):
        assert max(abs(g.unweighted) for g in sources.weight_map_graphs('weight-only', method)) < 0.005


def test_oslom_needs_a_far_clearer_channel_than_the_baseline() -> None:
    """OSLOM recovers a weights-only cover well only with two-valued weights, large communities, and contrast >= 19."""
    oslom = {(c.weight_mu, c.channel, c.communities): c for c in sources.weight_map('weight-only')}
    baseline = {(c.weight_mu, c.channel, c.communities): c for c in sources.weight_map('weight-only', 'Leiden')}
    much = {key for key, cell in oslom.items() if cell.weighted > 0.4}
    assert much == {(w, 'two-level', '150-300') for w in (0.01, 0.05)}
    # where the baseline recovers anything at all, OSLOM recovers less, from a contrast of 9 down
    for key, cell in oslom.items():
        if cell.nominal_contrast <= 9 and baseline[key].weighted > 0.01:
            assert cell.weighted < baseline[key].weighted, key


