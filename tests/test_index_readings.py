"""Tests for the method-comparison results re-read under every accuracy index.

The re-reading uses the same covers at the same settings as the Omega reading, and the tests also check which
statements move under the other indices.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import pytest

from coverchecks.report import sources

# the first realization, from which the published figures were read
R0 = 'lfr-om2-r0'


def test_the_omega_reading_is_the_published_one() -> None:
    """Omega read through `index_readings` is the computation of the comparison paper's Table 3."""
    [omega] = [r for r in sources.index_readings(R0) if r.index == 'omega']
    for method in ('OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN'):
        for published in sources.compare_subsets(method, suite=R0):
            assert omega.rankings[published.subset].index(method) >= 0
    assert omega.winner[sources.SUBSETS[-1][0]].margin == pytest.approx(0.0764, abs=5e-5)


def test_the_other_indices_are_read_on_the_published_covers() -> None:
    """NMI_max and F1 agree with `index_margin.json`'s reading of the same covers, on one and on ten realizations."""
    for first in (True, False):
        with sources.first_realisation() if first else contextlib.nullcontext():
            rows = sources.run('index_margin.json')['rows']
        for suite, key in ((f'lfr-om2{"-r0" if first else ""}', 'om2'), (f'lfr-om3{"-r0" if first else ""}', 'om3')):
            _agree(suite, key, rows)


def _agree(suite: str, key: str, rows: list[dict]) -> None:
    scores = {(s.method, s.stem): s for s in sources.method_scores(suite)}
    for row in (r for r in rows if r['suite'] == key):
        oslom, leiden = scores['OSLOM', row['stem']], scores[sources.BASELINE, row['stem']]
        assert oslom.accuracy('onmi') == pytest.approx(row['detector_onmi_max'], abs=1e-12)
        assert leiden.accuracy('f1') == pytest.approx(row['baseline_f1'], abs=1e-12)
        assert oslom.accuracy('onmi', 'own') == pytest.approx(row['detector_onmi_max_own'], abs=1e-12)


def test_every_method_carries_every_index_on_every_family() -> None:
    for suite in sources.COMPARISON_SUITES:
        for score in sources.method_scores(suite):
            for index in sources.ACCURACY_INDICES:
                for selection in sources.INDEX_SELECTIONS:
                    assert not math.isnan(score.accuracy(index, selection)), (suite, score.stem, index)


def test_an_index_at_its_own_best_is_never_below_it_at_omegas_setting() -> None:
    for score in sources.method_scores():
        for index in ('onmi', 'f1'):
            assert score.accuracy(index, 'own') >= score.accuracy(index, 'omega') - 1e-12


def test_the_crossing_holds_under_every_reading() -> None:
    assert {r.crossing_mu for r in sources.index_readings()} == {0.6}


def test_only_the_whole_suite_ranking_moves_and_only_under_nmi() -> None:
    moved = [c for c in sources.index_statement_changes(R0) if c.moves]
    whole = sources.SUBSETS[0][0]
    ranking = {(c.index, c.selection) for c in moved if c.statement == f'ranking, {whole}'}
    assert ranking == {('onmi', 'omega'), ('onmi', 'own')}
    sign = {(c.index, c.selection) for c in moved if c.statement.endswith(whole) and 'against' in c.statement}
    assert sign == ranking, 'the winner goes above the bar on the whole suite, not significantly'
    others = {c.statement for c in moved} - {f'ranking, {whole}', f'{sources.WINNER} against {sources.BASELINE}, {whole}'}
    assert others == {'winner and baseline near zero at the highest mu'}


def test_the_tie_at_the_bottom_is_an_omega_and_nmi_statement() -> None:
    """F1 is not chance-corrected, so a wrong but plausibly sized partition keeps a floor."""
    floors = {(r.index, r.selection): r.floor for r in sources.index_readings(R0)}
    assert round(floors['omega', 'omega'][sources.WINNER], 4) == 0.0
    assert round(floors['omega', 'omega'][sources.BASELINE], 4) == 0.0209
    assert floors['f1', 'omega'][sources.BASELINE] > sources.NEAR_ZERO


def test_an_unknown_index_or_selection_is_refused() -> None:
    [score] = sources.method_scores()[:1]
    with pytest.raises(ValueError, match='index must be one of'):
        score.accuracy('ari')
    with pytest.raises(ValueError, match='index must be one of'):
        score.accuracy('onmi', 'best')


def test_a_comparison_without_the_other_indices_reads_as_missing(tmp_path: Path, monkeypatch) -> None:
    row = {'method': 'X', 'stem': 'g', 'mu': 0.3, 'planted_overlap': 10.0, 'gt_omega': 0.5,
           'gt_omega_lottery': 0.5, 'runs': 5, 'k': 20.0, 'planted_k': 21.0}
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': [row]}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)
    [score] = sources.method_scores()
    assert score.accuracy() == 0.5
    assert math.isnan(score.accuracy('onmi'))
