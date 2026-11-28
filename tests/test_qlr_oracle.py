"""Tests for Q_lr's external oracle (`scripts/eval_qlr_oracle.py`).

The constructed-graph identities and the ring-of-rings reproduction of Kim, Son, and Jeong's analytic curves run
live, and the verdict at LFR scale is read from `runs/qlr_oracle.json`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from coverchecks.report import sources


def _oracle() -> Any:
    spec = importlib.util.spec_from_file_location('qlr_oracle_script', Path('scripts/eval_qlr_oracle.py'))
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['qlr_oracle_script'] = module
    spec.loader.exec_module(module)
    return module


def test_constructed_graphs_pass_every_identity() -> None:
    """The dense oracle agrees with the closed form, and the one-community identities hold.

    `constructed_checks` raises unless the conventions coincide without a dangling node, the collapsed algebra
    equals the dense pair sum at an exact PageRank vector, and a one-community partition scores zero under the
    published convention and -alpha * P_dangling under the implementation's.
    """
    results = _oracle().constructed_checks()
    assert results['dangling']['dangling_mass'] > 0, 'the dangling variant must actually have dangling mass'
    assert results['dangling']['one_community_implementation'] < 0, 'the offset is a deficit, not a surplus'


def test_the_ring_model_reproduces_the_printed_curves() -> None:
    """The ring model reproduces Equations 21 and 22 of Kim et al. (2010) at their alpha = 1, over the weight grid.

    Every rotation of the eight-node window reproduces Equation 22, since stationary flow is conserved along each
    small ring and every cut within a ring costs the same.
    """
    ring = _oracle().ring_checks()
    assert ring['eq22_rotation_invariant'] is True
    assert max(row['eq21_error'] for row in ring['weights']) < 1e-9


def test_the_deposited_run_says_the_conventions_never_engage() -> None:
    """On every graph the criteria paper scores Q_lr on, the dangling conventions give the same matrix."""
    data = json.loads(Path('runs/qlr_oracle.json').read_text())
    assert data['summary']['lfr_dangling_total'] == 0
    assert data['summary']['dblp_dangling_total'] == 0
    assert data['summary']['granularity_dangling_total'] == 0
    assert data['summary']['clique_ring_dangling_total'] == 0
    assert data['summary']['max_convention_delta_on_paper_graphs'] == 0.0
    # NetworkX's PageRank iteration tolerance, not a disagreement
    # the exact-pi algebra comparison is at machine precision (asserted by the producer and by `sources.qlr_oracle`)
    assert data['summary']['max_oracle_delta'] < 2e-4
    for row in data['lfr']:
        for convention in ('published', 'implementation'):
            floor = max(row['singletons'][convention], row['one_community'][convention])
            assert row['planted'][convention] > floor, f"{row['stem']}: planted must outscore both degenerates"


def test_the_sources_reduction_matches_the_comparison_paper_sentence() -> None:
    """`sources.qlr_oracle` counts nine LFR partitions, ten DBLP subsamples, and 70 granularity graphs."""
    verdict = sources.qlr_oracle()
    assert (verdict.lfr_partitions, verdict.dblp_subsamples, verdict.granularity_graphs) == (9, 10, 70)
    # every ring the resolution-limit run scored
    assert verdict.clique_rings == len(sources.run('resolution_limit.json'))
    assert verdict.lfr_dangling == verdict.dblp_dangling == verdict.granularity_dangling == verdict.clique_ring_dangling == 0
    assert verdict.convention_delta == 0.0
    assert verdict.algebra_error < 1e-12
    assert verdict.ring_error < 1e-9
