"""Tests for the readers of the undirected projection, which pair its results with the directed ones."""

from __future__ import annotations

import math

import pytest

from coverchecks.report import sources

OVERLAP = sources.SUBSETS[-1][0]


@pytest.fixture(scope='module')
def matched() -> dict[str, sources.ProjectionPair]:
    return {row.method: row for row in sources.projection_pairs(OVERLAP)}


def test_every_method_of_the_comparison_ran_on_the_projection(matched: dict[str, sources.ProjectionPair]) -> None:
    """The projection carries the 1,000-node comparison's eight methods, in order, and not the Infomap control."""
    assert tuple(matched) == sources.COMPARISON_METHODS


def test_the_directed_column_is_table_twos(matched: dict[str, sources.ProjectionPair]) -> None:
    """On the same graphs as `tab:methods`, the directed mean is that table's overlap column."""
    for method in sources.COMPARISON_METHODS:
        if method == sources.BASELINE:
            continue
        [row] = [c for c in sources.compare_subsets(method) if c.subset == OVERLAP]
        assert matched[method].graphs == row.graphs
        assert math.isclose(matched[method].directed, row.score, abs_tol=1e-12)
        assert math.isclose(matched[sources.BASELINE].directed, row.baseline, abs_tol=1e-12)


def test_the_difference_is_the_mean_of_the_pairs(matched: dict[str, sources.ProjectionPair]) -> None:
    for row in matched.values():
        assert math.isclose(row.difference, row.undirected - row.directed, abs_tol=1e-12)
        assert row.higher <= row.compared <= row.graphs


@pytest.mark.parametrize('protocol', sources.SELECTION_PROTOCOLS)
def test_every_protocol_is_read_on_the_same_graphs(protocol: str) -> None:
    rows = sources.projection_pairs(OVERLAP, protocol)
    assert {row.graphs for row in rows} == {150}


def test_only_slpas_grid_differs_on_the_projection() -> None:
    """The projection uses the directed comparison's grids, with SLPA's direction-aware weighting held constant."""
    directed, projected = sources.comparison_grid('lfr-om2'), sources.comparison_grid('lfr-om2-undirected')
    assert set(projected) == set(sources.COMPARISON_METHODS)
    assert {m for m in projected if projected[m] != directed[m]} == {'SLPA'}
    assert projected['SLPA'] * 2 == directed['SLPA']


@pytest.mark.parametrize('corpus', list(sources.TRANSFER_CORPORA))
def test_the_real_graphs_projection_reads_the_same_methods(corpus: str) -> None:
    """The real graphs' projection rows follow the directed rows' order and graphs."""
    directed = {t.method: t for t in sources.transfer_methods(corpus)}
    projected = sources.transfer_projection(corpus)
    assert [t.method for t in projected] == list(directed)
    for row in projected:
        assert row.graphs == directed[row.method].graphs
        expected = directed[row.method].settings // (2 if row.method.startswith('SLPA') else 1)
        # OSLOM's grid matches too, its threshold continued alike on the directed graphs and the projections
        assert row.settings == expected, row.method
        if row.method == 'OSLOM':
            # over the 25 wiki-topcats projections, the setting selected under Omega lies at the lowest threshold,
            # where the last step added 0.0015, an edge but not one that limits the method
            # (comparison paper, Section 4.3)
            assert not any(e['parameter'] == 'threshold' and e['last_step'] > sources.EDGE_STEP
                           for s in row.selected.values() for e in s['edges']), corpus
