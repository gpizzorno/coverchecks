"""Tests for the whole-suite comparison by scope.

On the main suite the best overlapping method is above the partition baseline on the graphs with planted overlap,
and on the first realization the whole-suite deficit comes from the nine graphs without planted overlap, its sign
turning on one of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverchecks.report import sources


def _margins(suite: str = 'lfr-om2') -> dict[tuple[str, str], sources.ScopedMargin]:
    return {(r.method, r.scope): r for r in sources.scoped_margins(suite)}


# --- the first realization's figures (`-r0`) -------------------------------------------------
# the ten-realization figures are in `tests/test_replicated_suites.py`

R0 = 'lfr-om2-r0'


def test_the_overlap_graph_means_are_reproduced() -> None:
    margins = _margins(R0)
    oslom = margins['OSLOM', 'overlapping']
    assert oslom.graphs == 27
    assert (round(oslom.score, 4), round(oslom.baseline, 4), round(oslom.margin, 4)) == (0.5335, 0.5233, 0.0102)
    assert {m: round(margins[m, 'overlapping'].score, 4) for m in ('SLPA', 'ego-splitting', 'CD-DAWN')} == {
        'SLPA': 0.4358, 'ego-splitting': 0.3653, 'CD-DAWN': 0.2284}


def test_the_whole_suite_deficit_comes_from_the_graphs_without_overlap() -> None:
    margins = _margins(R0)
    assert round(margins['OSLOM', 'all'].margin, 4) == -0.0088
    assert round(margins['OSLOM', 'zero-overlap'].margin, 4) == -0.0657
    scores = {(s.method, s.mu): s.gt_omega for s in sources.method_scores(R0) if s.planted_overlap == 0}
    printed = {0.6: (0.982, 0.997), 0.7: (0.458, 0.868), 0.75: (0.022, 0.156), 0.8: (0.000, 0.032)}
    for mu, (mine, theirs) in printed.items():
        assert (round(scores['OSLOM', mu], 3), round(scores[sources.BASELINE, mu], 3)) == (mine, theirs)


def test_one_graph_decides_the_whole_suite_sign() -> None:
    whole = _margins(R0)['OSLOM', 'all']
    assert whole.pivots == ('lfr_mu70_on0_om2',)
    assert round(whole.loo_high, 4) == 0.0027
    assert not whole.sign_stable


def test_the_losses_are_where_the_assessment_puts_them() -> None:
    scores = sources.method_scores(R0)
    baseline = {s.stem: s.gt_omega for s in scores if s.method == sources.BASELINE}
    losses = [s for s in scores if s.method == 'OSLOM' and s.gt_omega < baseline[s.stem]]
    assert len(losses) == 17
    assert sum(1 for s in losses if s.mu >= 0.6) == 16
    [early] = [s for s in losses if s.mu <= 0.5]
    assert early.stem == 'lfr_mu50_on100_om2'
    assert round(early.gt_omega - baseline[early.stem], 4) == -0.0075  # -0.007 when truncated


def test_the_published_subset_margin_is_the_same_number_by_either_route() -> None:
    """The last column of the comparison paper's Table 3 and the matching scope here are one computation."""
    [published] = [c for c in sources.compare_subsets('OSLOM') if 'overlapping' in c.subset]
    assert _margins()['OSLOM', 'overlapping, detectable'].margin == pytest.approx(published.margin)


# --- the derived count -----------------------------------------------------------------------


def test_the_count_on_each_family() -> None:
    """Three of the four overlapping methods are below the partition baseline on the graphs with planted overlap.

    The count holds on every family, and on the three-membership suite's first realization alone it is all four.
    """
    for suite in ('lfr-om2', 'lfr-om3', 'sbm'):
        assert sources.below_partitioner_count(suite) == 'three of the four', suite
    assert sources.below_partitioner_count('lfr-om2-r0') == 'three of the four'
    assert sources.below_partitioner_count('lfr-om3-r0') == 'all four'
    assert sources.below_partitioner_count('sbm-r0') == 'three of the four'


def test_a_count_one_graph_can_change_is_refused() -> None:
    """On the first realization one graph reverses the whole-suite sign, and over ten realizations none does."""
    with pytest.raises(ValueError, match='turns on one graph'):
        sources.below_partitioner_count(R0, 'all')
    # three on OSLOM's extended grid, where its whole-suite margin is positive and not significant
    assert sources.below_partitioner_count('lfr-om2', 'all') == 'three of the four'


# --- the definitions, on constructed inputs ---------------------------------------------------


def _score(method: str, stem: str, omega: float, *, mu: float = 0.3, overlap: float = 10.0) -> dict:
    return {'method': method, 'stem': stem, 'mu': mu, 'planted_overlap': overlap, 'gt_omega': omega,
            'gt_omega_lottery': omega, 'runs': 5, 'k': 20.0, 'planted_k': 21.0}


def _write(tmp_path: Path, monkeypatch, rows: list[dict]) -> None:
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)


def test_a_pivot_is_a_graph_whose_removal_flips_the_sign(tmp_path: Path, monkeypatch) -> None:
    rows = [
        _score('X', 'a', 0.60), _score(sources.BASELINE, 'a', 0.50),   # 0.10
        _score('X', 'b', 0.60), _score(sources.BASELINE, 'b', 0.55),   # 0.05
        _score('X', 'c', 0.20), _score(sources.BASELINE, 'c', 0.50),   # -0.30, decides the sign
    ]
    _write(tmp_path, monkeypatch, rows)
    [row] = [r for r in sources.scoped_margins() if r.scope == 'all']
    assert row.margin == pytest.approx(-0.05)
    assert row.pivots == ('c',)
    assert row.loo_high == pytest.approx(0.075)


def test_a_tie_is_neither_a_win_nor_a_loss(tmp_path: Path, monkeypatch) -> None:
    rows = [_score('X', 'a', 1.0), _score(sources.BASELINE, 'a', 1.0),
            _score('X', 'b', 0.6), _score(sources.BASELINE, 'b', 0.5)]
    _write(tmp_path, monkeypatch, rows)
    [row] = [r for r in sources.scoped_margins() if r.scope == 'all']
    assert (row.wins, row.losses) == (1, 0)


def test_the_scopes_partition_by_overlap_and_by_mu(tmp_path: Path, monkeypatch) -> None:
    rows = []
    for stem, mu, overlap in (('a', 0.3, 0.0), ('b', 0.3, 10.0), ('c', 0.7, 0.0), ('d', 0.7, 30.0)):
        rows += [_score('X', stem, 0.5, mu=mu, overlap=overlap),
                 _score(sources.BASELINE, stem, 0.4, mu=mu, overlap=overlap)]
    _write(tmp_path, monkeypatch, rows)
    graphs = {r.scope: r.graphs for r in sources.scoped_margins()}
    assert graphs['all'] == 4
    assert graphs['overlapping'] + graphs['zero-overlap'] == 4
    assert graphs['detectable'] + graphs['beyond'] == 4
    assert graphs['overlapping, detectable'] == 1


def test_a_method_missing_a_graph_is_refused(tmp_path: Path, monkeypatch) -> None:
    rows = [_score('X', 'a', 0.5), _score(sources.BASELINE, 'a', 0.4), _score(sources.BASELINE, 'b', 0.4)]
    _write(tmp_path, monkeypatch, rows)
    with pytest.raises(ValueError, match='no lfr-om2 score'):
        sources.scoped_margins()


def test_the_count_says_all_only_when_every_method_is_below(tmp_path: Path, monkeypatch) -> None:
    rows = []
    for stem in ('a', 'b', 'c'):
        rows += [_score('X', stem, 0.3), _score('Y', stem, 0.35), _score(sources.BASELINE, stem, 0.4)]
    _write(tmp_path, monkeypatch, rows)
    assert sources.below_partitioner_count(scope='all') == 'all two'
