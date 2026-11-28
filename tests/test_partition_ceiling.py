"""Tests for the partition ceiling and the collapse ablation.

The two quantities show whether the winner's margin comes from multiple membership. The collapse rules are checked on
constructed covers with known answers, and the deposited results against the comparison's margins.
"""

from __future__ import annotations

import contextlib
import importlib.util
import random
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.report import sources

_SPEC = importlib.util.spec_from_file_location(
    'eval_partition_ceiling', Path(__file__).parent.parent / 'scripts' / 'eval_partition_ceiling.py')
assert _SPEC is not None
assert _SPEC.loader is not None
ceiling = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ceiling)


def _held(cover: dict) -> dict:
    return {node: len(communities) for node, communities in ceiling.memberships(cover).items()}


# --- the rules ------------------------------------------------------------------------------------


def test_on_a_partition_collapse_is_the_identity_and_the_ceiling_is_one() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (3, 4), (4, 5)])
    truth = {0: [0, 1, 2], 1: [3, 4, 5]}
    for rule in (ceiling.arc_majority(graph, truth), ceiling.by_size(truth, largest=True),
                 ceiling.by_size(truth, largest=False), ceiling.uniform(random.Random(1))):
        assert {c: sorted(m) for c, m in ceiling.collapse(truth, rule).items()} == truth
    result = ceiling.ceiling(graph, truth, sorted(graph), seed=1)
    assert result['best'] == {'omega': pytest.approx(1.0), 'onmi': pytest.approx(1.0), 'f1': pytest.approx(1.0)}


def test_collapsing_never_adds_a_membership() -> None:
    rng = random.Random(7)
    nodes = list(range(40))
    cover = {c: rng.sample(nodes, 12) for c in range(6)}
    graph = nx.gnp_random_graph(40, 0.2, seed=7, directed=True)
    before = _held(cover)
    for rule in (ceiling.arc_majority(graph, cover), ceiling.by_size(cover, largest=True),
                 ceiling.by_size(cover, largest=False), ceiling.uniform(rng)):
        after = _held(ceiling.collapse(cover, rule))
        assert set(after) == set(before), 'no node is dropped or added'
        assert all(after[node] == 1 <= before[node] for node in after)


def test_arc_majority_keeps_a_node_where_its_arcs_go() -> None:
    # node 2 is in both, with one arc into community 0 and three arcs, in and out, with community 1
    graph = nx.DiGraph([(2, 0), (3, 2), (2, 4), (4, 2)])
    cover = {0: [0, 1, 2], 1: [2, 3, 4]}
    collapsed = ceiling.collapse(cover, ceiling.arc_majority(graph, cover))
    assert 2 in collapsed[1]
    assert 2 not in collapsed[0]


def test_the_size_rules_and_their_ties() -> None:
    cover = {0: [0, 1, 2, 3], 1: [3, 4], 2: [3, 5]}
    assert 3 in ceiling.collapse(cover, ceiling.by_size(cover, largest=True))[0]
    # communities 1 and 2 are both the smallest, and the tie goes to the lower label
    assert 3 in ceiling.collapse(cover, ceiling.by_size(cover, largest=False))[1]


def test_an_unplaced_node_stays_unplaced() -> None:
    cover = {0: [0, 1], 1: [1, 2]}
    collapsed = ceiling.collapse(cover, ceiling.by_size(cover, largest=True))
    assert sorted(n for members in collapsed.values() for n in members) == [0, 1, 2]


# --- the deposited results ----------------------------------------------------------------------


def test_the_rescored_covers_are_the_sweeps() -> None:
    """The producer's scorer reproduces every sweep's accuracy, so the collapse is compared like for like."""
    for suite in sources.CEILING_SUITES:
        for graph in sources.run(sources.CEILING_SUITES[suite])['graphs']:
            selected = graph['oslom']['selected']
            assert selected['detected']['omega'] == pytest.approx(selected['sweep_gt_omega_mean'], abs=1e-12)


def test_the_margins_are_the_published_ones() -> None:
    """The margins reproduce `sources.generalisation()`'s by an independent route, over ten realizations and one."""
    for first in (False, True):
        published = {(c.suite, c.planted_overlap): c.margin for c in sources.generalisation(first_realisation=first)}
        with sources.first_realisation() if first else contextlib.nullcontext():
            for suite in sources.CEILING_SUITES:
                for cell in sources.ceiling_cells(suite):
                    if cell.stratum == 'detectable' and cell.planted_overlap > 0:
                        assert cell.margin == pytest.approx(published[suite, cell.planted_overlap], abs=1e-12)


def test_the_ceiling_is_one_on_every_graph_without_planted_overlap() -> None:
    for suite in sources.CEILING_SUITES:
        for graph in sources.ceiling_graphs(suite):
            if graph.planted_overlap == 0:
                assert graph.ceiling == {'omega': 1.0, 'onmi': 1.0, 'f1': 1.0}, graph.stem


def test_under_omega_the_lfr_margin_is_all_multiple_membership() -> None:
    """Collapsed to one membership, the winner falls below Leiden at every level, pooled and on one realization."""
    cells = [c for c in sources.ceiling_cells('lfr-om2') if c.stratum == 'detectable' and c.planted_overlap > 0]
    assert all(c.margin > 0 > c.collapsed_margin for c in cells)
    with sources.first_realisation():
        first = [c for c in sources.ceiling_cells('lfr-om2') if c.stratum == 'detectable' and c.planted_overlap > 0]
    assert all(c.margin > 0 > c.collapsed_margin for c in first)
    assert sum(c.above_ceiling for c in first) == 11


def test_on_the_block_model_part_of_the_margin_survives_collapse() -> None:
    cells = {c.planted_overlap: c for c in sources.ceiling_cells('sbm')
             if c.stratum == 'detectable' and c.planted_overlap > 0}
    assert cells[30.0].collapsed_margin > 0
    assert cells[50.0].collapsed_margin > 0
    assert cells[50.0].collapsed_wins >= 0.9 * cells[50.0].graphs
    with sources.first_realisation():
        first = {c.planted_overlap: c for c in sources.ceiling_cells('sbm')
                 if c.stratum == 'detectable' and c.planted_overlap > 0}
    assert first[50.0].collapsed_wins == 5


def test_the_cap_families_reproduce_their_sweeps_and_their_margins() -> None:
    """In the four- and five-membership suites, the covers are the sweeps', and the margins `tab:multiplicity`'s.

    These suites have no separate first realization, so they are checked apart from the tests above.
    """
    published = {(sources.MULTIPLICITY_SUITES[c.cap], c.planted_overlap): c.margin['omega']
                 for c in sources.multiplicity_margins()}
    for suite, name in sources.CAP_CEILING_SUITES.items():
        for graph in sources.run(name)['graphs']:
            selected = graph['oslom']['selected']
            assert selected['detected']['omega'] == pytest.approx(selected['sweep_gt_omega_mean'], abs=1e-12)
        for graph in sources.ceiling_graphs(suite):
            if graph.planted_overlap == 0:
                assert graph.ceiling == {'omega': 1.0, 'onmi': 1.0, 'f1': 1.0}, graph.stem
        for cell in sources.ceiling_cells(suite):
            if cell.stratum == 'detectable' and cell.planted_overlap > 0:
                assert cell.margin == pytest.approx(published[suite, cell.planted_overlap], abs=1e-12)
