"""Tests for the declared mixing parameter, the requested or the realized value (`sources.MIXING`).

The realized value has one source, `runs/planted_graphs.json`, built from the suites' own indexes.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from coverchecks.report import sources

REPORT = Path(sources.__file__).parents[1]


# --- the realized values ------------------------------------------------------------------------


def test_the_realised_ranges_are_the_assessments() -> None:
    expected = {
        0.1: ('0.117', '0.118'), 0.2: ('0.221', '0.228'), 0.3: ('0.342', '0.353'), 0.4: ('0.442', '0.456'),
        0.5: ('0.527', '0.546'), 0.6: ('0.616', '0.630'), 0.7: ('0.723', '0.741'), 0.75: ('0.770', '0.784'),
        0.8: ('0.821', '0.840'),
    }
    cells = {c.requested_mu: c for c in sources.realised_ranges('lfr-om2')}
    assert {mu: (f'{c.low:.3f}', f'{c.high:.3f}') for mu, c in cells.items()} == expected
    assert all(c.graphs == 4 for c in cells.values())


def test_every_requested_half_graph_is_realised_above_the_boundary() -> None:
    """Every graph requested at mu = 0.5 is realized above it, so the readings of "mu <= 0.5" differ by those graphs."""
    for family in ('lfr-om2', 'lfr-om3', 'sbm'):
        [half] = [c for c in sources.realised_ranges(family) if c.requested_mu == sources.DETECTABLE_MU]
        assert half.low > sources.DETECTABLE_MU, family


def test_two_independent_measurements_of_realised_mixing_agree() -> None:
    """The suite index and the Leiden baseline files measured the realized mixing separately, and agree to 1e-12."""
    graphs = sources.planted_graphs()
    for name in ('lfr_leiden_baseline.json', 'om3_leiden_baseline.json', 'sbm_leiden_baseline.json'):
        for row in sources.run(name):
            assert row['mu'] == pytest.approx(graphs[row['stem']].realised_mu, abs=1e-12), row['stem']


def test_the_requested_value_in_every_results_file_is_the_indexs() -> None:
    """The producers parse mu from the stem, and it equals the index's record of the generator's request."""
    graphs = sources.planted_graphs()
    for suite in sources.COMPARISON_SUITES:
        for score in sources.method_scores(suite):
            assert score.mu == graphs[score.stem].requested_mu, score.stem
    for suite in sources.STABILITY_SUITES:
        for point in sources.setting_points(suite):
            assert point.mu == graphs[point.stem].requested_mu, point.stem


def test_every_scored_graph_has_a_realised_value() -> None:
    for suite in sources.COMPARISON_SUITES:
        assert not any(math.isnan(s.realised_mu) for s in sources.method_scores(suite)), suite
    assert not any(math.isnan(a.realised_mu) for a in sources.weight_arms())


# --- the declared choice --------------------------------------------------------------------------


def test_the_paper_is_currently_cut_on_the_requested_value() -> None:
    """Every subset by mixing is cut on the requested value."""
    assert sources.MIXING == 'requested'


def test_the_declared_choice_is_what_every_threshold_reads() -> None:
    [score] = [s for s in sources.method_scores() if s.stem == 'lfr_mu50_on100_om2' and s.method == 'OSLOM']
    assert score.mixing == 0.5
    with sources.declared_mixing('realised'):
        assert score.mixing == score.realised_mu > 0.5
        detectable = [c for c in sources.compare_subsets('OSLOM', suite='lfr-om2-r0') if c.subset.endswith('overlapping')]
        assert detectable[0].graphs == 12
        pooled = [c for c in sources.compare_subsets('OSLOM') if c.subset.endswith('overlapping')]
        assert pooled[0].graphs == 120
    assert sources.MIXING == 'requested'


def test_the_declared_choice_is_restored_after_an_error() -> None:
    with pytest.raises(RuntimeError), sources.declared_mixing('realised'):
        raise RuntimeError
    assert sources.MIXING == 'requested'


def test_an_unknown_choice_is_refused() -> None:
    with pytest.raises(ValueError, match='choose from'), sources.declared_mixing('nominal'):
        pass


def test_a_missing_realised_value_fails_only_when_it_is_wanted(tmp_path: Path, monkeypatch) -> None:
    row = {'method': 'X', 'stem': 'g', 'mu': 0.3, 'planted_overlap': 10.0, 'gt_omega': 0.5,
           'gt_omega_lottery': 0.5, 'runs': 5, 'k': 20.0, 'planted_k': 21.0}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': [row]}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)
    [score] = sources.method_scores()
    assert score.mixing == 0.3
    with sources.declared_mixing('realised'), pytest.raises(sources.MissingResultError, match='build_corpora'):
        _ = score.mixing


def test_no_emitter_parses_a_mixing_parameter_from_a_stem() -> None:
    """The stem is a name, and only the producers that write `lfr_mu50_...` read mu from it."""
    pattern = re.compile(r"""mu\(\\d|mu\[0-9\]|\.split\(['"]_['"]\)""")
    for path in sorted(REPORT.rglob('*.py')):
        assert not pattern.search(path.read_text()), path.name


def test_the_planted_index_refuses_a_stem_in_two_suites(tmp_path: Path) -> None:
    for directory in ('lfr-benchmarks', 'sbm-benchmarks'):
        (tmp_path / directory).mkdir()
        (tmp_path / directory / 'index.json').write_text(json.dumps([{'stem': 'same'}]))
    with pytest.raises(ValueError, match='is in both'):
        sources.measure_planted_graphs(tmp_path)


# --- what the choice changes ------------------------------------------------------------------


def test_the_choice_moves_membership_and_no_sign() -> None:
    """The realized reading moves graph counts, but no margin's sign or significance at 0.05 against the baseline.

    The one ranking it moves, between two methods, is checked by `test_one_ranking_moves_with_the_label` (criteria
    paper, Section 3.4).
    """
    effects = sources.mixing_effects()
    changed = [e for e in effects if e.changes]
    assert changed
    assert [e for e in changed if e.changes != ('graphs',)] == [], 'only the graph counts move'
    assert {e.subset for e in changed if e.result == 'tab:methods'} == {
        s for s, _ in sources.SUBSETS if 'le' in s}, 'only the mu <= 0.5 subsets move. The band does not'


def test_the_winners_margin_under_the_realised_reading() -> None:
    with sources.declared_mixing('realised'):
        [row] = [c for c in sources.compare_subsets('OSLOM', suite='lfr-om2-r0') if c.subset.endswith('overlapping')]
    assert (row.graphs, row.wins, row.compared) == (12, 12, 12)
    assert round(row.margin, 4) == 0.0952



def test_one_ranking_moves_with_the_label() -> None:
    """The realized labels reverse one ranking, SLPA's above ego-splitting under Omega (criteria paper, Section 3.4).

    The ranking is on the graphs with planted overlap at mu <= 0.5, and rests on those at mu = 0.5. `mixing_effects`
    compares each method with the baseline only, so every ranking and verdict of the index and protocol readings is
    compared here.
    """
    readings = {}
    for choice in sources.MIXING_CHOICES:
        with sources.declared_mixing(choice):
            readings[choice] = [*sources.index_readings(), *sources.protocol_readings()]
    moved = set()
    for requested, realised in zip(readings['requested'], readings['realised'], strict=True):
        reading = (requested.index, requested.selection, requested.protocol)
        assert reading == (realised.index, realised.selection, realised.protocol)
        for subset, order in requested.rankings.items():
            if realised.rankings[subset] != order:
                swapped = {m for m, other in zip(order, realised.rankings[subset], strict=True) if m != other}
                moved.add((*reading, subset, frozenset(swapped)))
        for subset, verdict in requested.winner.items():
            other = realised.winner[subset]
            assert (verdict.margin > 0) == (other.margin > 0), (reading, subset)
            assert (verdict.p_value < 0.05) == (other.p_value < 0.05), (reading, subset)
    [(index, selection, protocol, subset, swapped)] = moved
    assert (index, selection, protocol) == ('omega', 'omega', 'oracle'), 'under Omega at its own best settings only'
    assert subset.endswith('overlapping'), 'on the graphs with planted overlap at mu <= 0.5'
    assert swapped == {'SLPA', 'ego-splitting'}, 'SLPA and ego-splitting trade places'
