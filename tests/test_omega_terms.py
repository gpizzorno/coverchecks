"""Tests for Omega's two terms by overlap level, and the planted covers' statistics (comparison paper, Section 5.3)."""

from __future__ import annotations

import contextlib

import pytest

from coverchecks.metrics.omega_index import omega_index, omega_terms
from coverchecks.report import sources


def test_the_terms_recompose_the_index() -> None:
    a = {0: [0, 1, 2], 1: [2, 3, 4]}
    b = {0: [0, 1], 1: [2, 3, 4]}
    observed, expected = omega_terms(a, b, list(range(5)))
    assert omega_index(a, b, list(range(5))) == pytest.approx((observed - expected) / (1 - expected))


def test_the_rescored_covers_score_as_the_sweeps_do() -> None:
    """Over ten realizations Leiden's score is its five-seed sweep's, and on the first its one-seed file's."""
    for first in (False, True):
        with sources.first_realisation() if first else contextlib.nullcontext():
            suites = sources.run('omega_terms.json')['suites']
        for graphs in suites.values():
            for graph in graphs:
                assert graph['oslom']['omega'] == pytest.approx(graph['oslom']['sweep_gt_omega_mean'], abs=1e-12)
                published = graph['leiden'].get('published_gt_omega', graph['leiden'].get('sweep_gt_omega_mean'))
                assert graph['leiden']['omega'] == pytest.approx(published, abs=1e-12)


def test_the_omega_margins_are_the_published_ones() -> None:
    cells = [c for c in sources.omega_terms_cells('lfr-om2') if c.planted_overlap > 0]
    pooled = {c.planted_overlap: c.margin for c in sources.generalisation() if c.suite == 'lfr-om2'}
    assert [round(c.omega_margin, 4) for c in cells] == [round(pooled[c.planted_overlap], 4) for c in cells]
    with sources.first_realisation():
        first = [c for c in sources.omega_terms_cells('lfr-om2') if c.planted_overlap > 0]
    assert [round(c.omega_margin, 4) for c in first] == [0.0568, 0.1061, 0.0663]


def test_the_uncorrected_margin_rises_and_the_correction_turns_it() -> None:
    """The margin in observed agreement rises up to 50 percent overlap, so Omega's turn is the chance correction's."""
    cells = [c for c in sources.omega_terms_cells('lfr-om2') if c.planted_overlap > 0]
    observed = [c.observed_margin for c in cells]
    assert 0 < observed[0] < observed[1] < observed[2]
    assert cells[1].omega_margin > max(cells[0].omega_margin, cells[2].omega_margin)


def test_the_planted_cover_statistics_are_reproduced() -> None:
    """The statistics are taken over the whole first realization, at every mixing parameter."""
    with sources.first_realisation():
        cells = {c.planted_overlap: c.planted for c in sources.omega_terms_cells('lfr-om2', 'all')}
    assert (round(100 * cells[0.0]['pair_share'], 1), round(100 * cells[50.0]['pair_share'], 1)) == (5.1, 7.5)
    assert round(cells[50.0]['mean_jaccard'], 3) == 0.012
    assert (cells[0.0]['communities'], cells[50.0]['communities']) == (21.0, 30.0)
    assert (round(100 * cells[0.0]['internal_share']), round(100 * cells[50.0]['internal_share'])) == (49, 35)
    assert round(100 * cells[0.0]['second_shared_per_community']) == 0
    assert round(100 * cells[50.0]['second_shared_per_community']) == 17
    assert all(round(100 * c['community_share']) == 5 for c in cells.values()), '5 per cent of the graph'
