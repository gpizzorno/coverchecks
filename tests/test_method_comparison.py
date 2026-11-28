"""Tests of the method comparison on the planted suites."""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path
from typing import cast

import pytest

from coverchecks.report import sources
from coverchecks.report.comparison.tables import comparison_tables

# the widest parameter spread that leaves nothing to tune
_NOTHING_TO_TUNE = 0.02


def _score(
    method: str,
    stem: str,
    omega: float,
    *,
    mu: float = 0.3,
    overlap: float = 10.0,
    lottery: float | None = None,
    runs: int = 5,
    k: float = 20.0,
    planted_k: float = 21.0,
) -> dict:
    return {
        'method': method, 'stem': stem, 'mu': mu, 'planted_overlap': overlap, 'gt_omega': omega,
        'gt_omega_lottery': omega if lottery is None else lottery,
        'runs': runs, 'k': k, 'planted_k': planted_k,
    }


def test_method_scores_round_trip(tmp_path: Path, monkeypatch) -> None:
    payload = {'rows': [_score('OSLOM', 'g1', 0.8), _score('Leiden', 'g1', 0.7)]}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps(payload))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert {s.method for s in sources.method_scores()} == {'OSLOM', 'Leiden'}


def test_the_margin_is_paired_on_the_graph(tmp_path: Path, monkeypatch) -> None:
    payload = {'rows': [
        _score('OSLOM', 'easy', 0.90), _score(sources.BASELINE, 'easy', 0.88),
        _score('OSLOM', 'hard', 0.30), _score(sources.BASELINE, 'hard', 0.10),
    ]}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps(payload))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    margins = {m.stem: m.gt_omega for m in sources.margin_over_baseline(sources.method_scores(), 'OSLOM')}
    assert margins['easy'] == pytest.approx(0.02)
    assert margins['hard'] == pytest.approx(0.20)


def test_a_graph_without_a_baseline_is_refused(tmp_path: Path, monkeypatch) -> None:
    payload = {'rows': [_score('OSLOM', 'orphan', 0.9)]}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps(payload))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(ValueError, match='no Leiden score'):
        sources.margin_over_baseline(sources.method_scores(), 'OSLOM')


def test_the_published_margins_are_reproduced() -> None:
    """OSLOM's margins on the first realization under the matched protocol are reproduced.

    The margins move with the leidenalg version through Leiden and the other methods that call it, but not through
    OSLOM, a compiled binary, or CD-DAWN.
    """
    scores = sources.method_scores('lfr-om2-r0')  # the first realization
    margins = sources.margin_over_baseline(scores, 'OSLOM')

    everywhere = [m.gt_omega for m in margins]
    focused = [m.gt_omega for m in margins if m.mu <= 0.5 and m.planted_overlap > 0]

    assert sum(everywhere) / len(everywhere) == pytest.approx(-0.0088, abs=5e-4)
    assert sum(focused) / len(focused) == pytest.approx(0.0764, abs=5e-4)


def test_the_margin_is_exactly_zero_where_both_methods_are_perfect() -> None:
    """On the first realization, at mu <= 0.5 with no planted overlap, both methods recover the planted cover exactly.

    Over ten realizations they do not quite (`tests/test_replicated_suites.py`).
    """
    margins = sources.margin_over_baseline(sources.method_scores('lfr-om2-r0'), 'OSLOM')
    ceiling = [m for m in margins if m.mu <= 0.5 and m.planted_overlap == 0]

    assert ceiling
    assert all(m.gt_omega == 0.0 for m in ceiling)


def test_a_method_run_once_per_setting_gains_nothing_from_the_unmatched_protocol(
    tmp_path: Path, monkeypatch,
) -> None:
    """The unmatched protocol's inflation comes from draws, not quality, so a method run once gains nothing."""
    payload = {'rows': [
        _score('Leiden', 'g1', 0.7, runs=1),
        _score('OSLOM', 'g1', 0.6, lottery=0.8, runs=25),
    ]}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps(payload))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    gaps = {row.method: row.inflation for row in sources.protocol_gap()}
    assert gaps['Leiden'] == 0.0
    assert gaps['OSLOM'] == pytest.approx(0.2)
    assert [row.method for row in sources.protocol_gap()] == ['Leiden', 'OSLOM']


def test_a_subset_comparison_is_paired_and_drops_ties(tmp_path: Path, monkeypatch) -> None:
    rows = []
    for i, (ours, theirs) in enumerate([(0.9, 0.8), (0.9, 0.8), (0.7, 0.7), (0.6, 0.8)]):
        rows += [_score('OSLOM', f'g{i}', ours), _score('Leiden', f'g{i}', theirs)]
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    whole = sources.compare_subsets('OSLOM')[0]
    assert whole.graphs == 4
    assert whole.compared == 3  # the tied graph is not counted either way
    assert whole.wins == 2


def test_a_method_missing_from_a_subset_is_refused(tmp_path: Path, monkeypatch) -> None:
    rows = [
        _score('Leiden', 'g1', 0.8), _score('Leiden', 'g2', 0.8),
        _score('OSLOM', 'g1', 0.9),
    ]
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(ValueError, match='no score on 1 graph'):
        sources.compare_subsets('OSLOM')


def test_an_unknown_subset_lists_the_known_ones(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(
        json.dumps({'rows': [_score('Leiden', 'g1', 0.8), _score('OSLOM', 'g1', 0.9)]}),
    )
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(ValueError, match='unknown subset'):
        sources.methods_ranked('every graph ever')


def test_the_collapse_pair_separates_a_wrong_answer_from_no_answer(
    tmp_path: Path, monkeypatch,
) -> None:
    """Both score about zero, and only `k` shows which method returned no answer."""
    rows = [
        _score('Leiden', 'g1', 0.02, mu=0.8, k=24.0),
        _score('OSLOM', 'g1', 0.00, mu=0.8, k=917.0),
    ]
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.collapse('OSLOM') == [(0.8, 0.0, 917.0)]
    assert sources.planted_k_range(0.8) == (21.0, 21.0)
    with pytest.raises(ValueError, match='no graph in the suite'):
        sources.planted_k_range(0.1)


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


def test_the_inertness_rows_carry_the_suite_they_were_measured_on(
    tmp_path: Path, monkeypatch,
) -> None:
    """The two suites have different absolute levels, so a spread is read beside its suite."""
    (tmp_path / 'oslom_configuration.json').write_text(json.dumps(_configuration()))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    rows = sources.inertness()
    assert {row.suite for row in rows} == {'unweighted suite', 'weighted suite, weighted'}
    assert max(row.spread for row in rows) < _NOTHING_TO_TUNE


def test_every_planted_family_is_scored_on_the_same_grid(monkeypatch) -> None:
    """The three planted families hold the same number of graphs and of methods."""
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))

    shapes = {
        suite: (len({s.stem for s in sources.method_scores(suite)}),
                len({s.method for s in sources.method_scores(suite)}))
        for suite in sources.COMPARISON_SUITES
    }
    assert len(set(shapes.values())) == 1, shapes


def test_the_generalisation_table_excludes_zero_overlap_graphs(monkeypatch) -> None:
    """Both methods score exactly 1.0 there, so a per-graph winner would be decided by a tie-break."""
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))

    assert all(cell.planted_overlap > 0 for cell in sources.generalisation())


def test_the_two_controls_point_in_opposite_directions(monkeypatch) -> None:
    """The margin survives the second generator but not a higher membership cap (comparison paper, Section 5.4)."""
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))
    cells = {(c.suite, c.planted_overlap): c for c in sources.generalisation()}

    # the block-model generator keeps the margin, which widens with overlap
    assert cells[('sbm', 50.0)].margin > cells[('sbm', 10.0)].margin
    assert cells[('sbm', 50.0)].wins >= 0.95 * cells[('sbm', 50.0)].graphs
    # raising the membership cap closes it, and the per-graph values straddle zero
    assert cells[('lfr-om3', 50.0)].margin < cells[('lfr-om2', 50.0)].margin
    assert cells[('lfr-om3', 50.0)].margin_min < 0


def _slpa_grids(family: str) -> list[dict]:
    """Return the recorded SLPA grids of one sweep family (e.g. 'lfr_mu', 'wtc_sub', 'eu_slpa')."""
    root = Path(__file__).resolve().parents[1] / 'runs'
    grids = []
    for manifest in sorted(root.glob(f'{family}*/manifest.json')):
        data = json.loads(manifest.read_text())
        if data.get('method') == 'slpa':
            grids.append(data['grid'])
    assert grids, family
    return grids


def test_slpa_ran_with_the_grids_and_size_stage_of_appendix_a() -> None:
    """The runs and code hold the SLPA grids, iteration budgets, and size stage of the comparison paper's Appendix A."""
    import importlib  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    grid_rows = cast('str', comparison_tables['tab:grids'].emitter())

    # planted suites: r from 0.05 to 0.2, s_min 10 or 20, ceiling 150, split 100, and T = 20
    for family in ('lfr_mu', 'om3_lfr', 'sbm_mu'):
        for grid in _slpa_grids(family):
            assert (min(grid['threshold']), max(grid['threshold'])) == (0.05, 0.2)
            assert grid['min_community_size'] == [10, 20]
            assert grid['max_community_size'] == [150]
            assert [r[1] for r in grid['target_size_range']] == [100]
            assert grid['max_iterations'] == [20]
    # the comparison continues the threshold past 0.2 (`pext_slpa_`), so the pooled grid runs to 0.5
    extension = [g['threshold'] for g in _slpa_grids('pext_slpa_')]
    assert (min(min(t) for t in extension), max(max(t) for t in extension)) == (0.25, 0.5)
    assert r'Threshold \textit{r} & 0.05 to 0.5 (9) & 0.1' in grid_rows
    # the criteria paper's name for s_min, since "size floor" is the 20-member filter alone
    assert r'Lower size threshold \textit{s}\tmsubx{\textup{min}} & 10, 20 & 10' in grid_rows
    # real graphs: all six axes vary, T is 20 or 50, and r runs from 0.1 to 0.3
    for family in ('wtc_sub', 'eu_slpa'):
        for grid in _slpa_grids(family):
            assert all(len(values) > 1 for values in grid.values()), 'all six axes are swept'
            assert grid['max_iterations'] == [20, 50]
            assert (min(grid['threshold']), max(grid['threshold'])) == (0.1, 0.3)
    # the reference-free diagnostics: r = 0.15, T = 50, and no size stage
    diagnostics = importlib.import_module('coverchecks.diagnostics')
    assert diagnostics.SLPA_ITERATIONS == 50
    assert sources.SHARED_SLPA_THRESHOLD == 0.15

    # the larger iteration budget helps slightly on one real graph and costs slightly on the other
    root = Path(__file__).resolve().parents[1] / 'runs'
    effect = {}
    for name, pattern in (('eu', 'eu_slpa/results.csv'), ('wtc', 'wtc_sub0*/results.csv')):
        frame = pd.concat(pd.read_csv(f) for f in root.glob(pattern))
        means = frame.groupby('max_iterations')['gt_omega_mean'].mean()
        effect[name] = means[50] - means[20]
    assert (effect['eu'] > 0) != (effect['wtc'] > 0), effect
    assert max(abs(v) for v in effect.values()) < 0.05, 'slightly'

    # the split size is the upper end of target_size_range, and the lower end is unused
    slpa_module = importlib.import_module('coverchecks.methods.slpa')
    import inspect  # noqa: PLC0415
    post = inspect.getsource(slpa_module._post_process_size_constraints)  # noqa: SLF001
    assert 'target_range[1]' in post
    assert 'target_range[0]' not in post


def test_link_communities_trails_the_baseline_on_planted_overlap() -> None:
    """Link communities trails the partition baseline on planted overlap (comparison paper, Section 5.1).

    It is below the baseline over the graphs with planted overlap on all six 1,000-node suites. At mu <= 0.5 it is
    below OSLOM, CoDA, SLPA, and ego-splitting on the five suites at the main suite's density, and below OSLOM and
    SLPA on the sparse suite.
    """
    dense = ('method_comparison_replicated.json', 'method_comparison_sbm_replicated.json',
             'method_comparison_om3_replicated.json', 'method_comparison_om4_replicated.json',
             'method_comparison_om5_replicated.json')
    for name in (*dense, 'method_comparison_sparse_replicated.json'):
        every = sources.run(name)['rows']
        assert (st.mean(row['gt_omega'] for row in every if row['method'] == 'link communities')
                < st.mean(row['gt_omega'] for row in every if row['method'] == sources.BASELINE)), name
        rows = [row for row in every if row['planted_overlap']]
        overall, low_mu = {}, {}
        for method in {row['method'] for row in rows}:
            overall[method] = st.mean(row['gt_omega'] for row in rows if row['method'] == method)
            low_mu[method] = st.mean(row['gt_omega'] for row in rows if row['method'] == method and row['mu'] <= 0.5)
        assert overall['link communities'] < overall[sources.BASELINE], name
        behind = [method for method in ('OSLOM', 'CoDA', 'SLPA', 'ego-splitting')
                  if low_mu['link communities'] < low_mu[method]]
        assert behind == (['OSLOM', 'CoDA', 'SLPA', 'ego-splitting'] if name in dense else ['OSLOM', 'SLPA']), (name, low_mu)


def test_the_sparse_suite_is_a_sixth_suite_of_the_thousand_node_band() -> None:
    """The sparse suite is read like the other 1,000-node suites, and tested in their Holm families."""
    assert 'lfr-sparse' in sources.HOLM_BANDS['1,000 nodes']
    assert 'lfr-sparse' not in sources.COMPARISON_SUITES
    assert 'lfr-sparse' not in sources.CAP_SUITES
    assert sources.comparison_grid('lfr-sparse') == sources.comparison_grid('lfr-om2')
    assert len({s.stem for s in sources.method_scores('lfr-sparse')}) == 360
