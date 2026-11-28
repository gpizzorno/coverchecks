"""Tests for where detection fails, and what exposes each failed cover without a reference cover.

The comparison and the stability analysis record the setting the matched protocol selects in different files, and the
tests check their join, the paired test at each mixing parameter, and the finding that stability exposes the failed
covers (comparison paper, Section 5.10).
"""

from __future__ import annotations

from statistics import fmean

import pytest

from coverchecks.report import sources

SUITES = pytest.mark.parametrize('suite', ['lfr-om2', 'sbm'])


@SUITES
def test_the_selected_point_is_the_cover_the_comparison_scored(suite: str) -> None:
    for method in sorted({s.method for s in sources.method_scores(suite)}):
        scores = {s.stem: s for s in sources.method_scores(suite) if s.method == method}
        points = sources.selected_points(suite, method)
        assert [p.stem for p in points] == list(scores), method
        assert all(p.accuracy == scores[p.stem].gt_omega for p in points), method
    # the partition baseline's settings never tie on Omega, so its community count is exactly the comparison's
    baseline = {s.stem: s.k_selected for s in sources.method_scores(suite) if s.method == sources.BASELINE}
    assert all(p.k == baseline[p.stem] for p in sources.selected_points(suite))


@SUITES
def test_compare_by_mu_pairs_the_graphs_of_each_mixing_parameter(suite: str) -> None:
    scores = sources.method_scores(suite)
    by_mu = sources.compare_by_mu('OSLOM', suite)
    assert list(by_mu) == sorted({s.mu for s in scores})
    for mu, row in by_mu.items():
        mine = {s.stem: s.gt_omega for s in scores if s.method == 'OSLOM' and s.mu == mu}
        theirs = {s.stem: s.gt_omega for s in scores if s.method == sources.BASELINE and s.mu == mu}
        assert row.graphs == len(mine) == len(theirs) == 40
        assert row.margin == pytest.approx(fmean(mine[stem] - theirs[stem] for stem in mine))


@SUITES
def test_stability_exposes_the_partition_baseline_where_its_shape_does_not(suite: str) -> None:
    """At mu = 0.8 the baseline's stability is under 0.15 on every graph, and its mean above 0.79 at each mu <= 0.5.

    Every one of those covers is a partition with almost no very small communities, which no shape diagnostic flags.
    """
    points = sources.selected_points(suite)
    floor = [p for p in points if p.mu == 0.8]
    assert len(floor) == 40
    assert all(p.overlap_pct == 0 and p.debris_pct < 1 for p in floor)  # ty: ignore[unsupported-operator]
    assert max(p.stability for p in floor) < 0.15
    for mu in {p.mu for p in points if p.mu <= sources.DETECTABLE_MU}:
        assert fmean(p.stability for p in points if p.mu == mu) > 0.79
