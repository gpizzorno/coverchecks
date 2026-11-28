"""Tests for consensus with and without the co-association weights (`scripts/eval_consensus_weighting.py`).

The check is reported in a footnote to the criteria paper's Section 7.1.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

_SPEC = importlib.util.spec_from_file_location(
    'eval_consensus_weighting', Path(__file__).parent.parent / 'scripts' / 'eval_consensus_weighting.py')
assert _SPEC is not None
assert _SPEC.loader is not None
weighting = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(weighting)


def test_each_stream_is_the_sweeps_own() -> None:
    """Both configurations repeat the consensus sweep's streams, with its seed base and OSLOM settings."""
    for stream in range(8):
        config = yaml.safe_load(Path(f'configs/consensus/advogato_undir_consensus_tau50_s{stream}.yaml').read_text())
        assert weighting.seed_base(stream) == config['random_seed_base']
        assert config['grid']['runs'] == [weighting.BASE_RUNS]
        assert config['grid']['max_iterations'] == [weighting.MAX_ITERATIONS]
        assert config['grid']['oslom_undir'] == [True]


def test_the_arms_differ_only_in_reading_the_co_association_weights() -> None:
    weighted, unweighted = weighting.detector(weighted=True), weighting.detector(weighted=False)
    assert {k: v for k, v in weighted.params.items() if k != 'weighted'} == \
        {k: v for k, v in unweighted.params.items() if k != 'weighted'}
    assert weighted.params['weighted'] is True
    assert unweighted.params['weighted'] is False
    assert weighted.params['oslom_undir'] is True


def test_identical_arms_differ_by_nothing() -> None:
    matrix = [[1.0 if i == j else 0.6 + 0.01 * (i + j) for j in range(6)] for i in range(6)]
    diff = weighting.paired_difference(matrix, matrix, draws=500)
    assert diff['difference'] == diff['low'] == diff['high'] == 0.0


def test_a_uniform_advantage_is_resolved_and_sized() -> None:
    low = [[1.0 if i == j else 0.6 for j in range(6)] for i in range(6)]
    high = [[1.0 if i == j else 0.7 for j in range(6)] for i in range(6)]
    diff = weighting.paired_difference(high, low, draws=500)
    assert diff['difference'] == pytest.approx(0.1)
    assert diff['low'] == pytest.approx(0.1)
    assert diff['share_positive'] == 1.0


def test_the_reduction_does_not_follow_the_resolution_of_the_covers() -> None:
    """Without the weights the covers are coarser at tau = 0.5 and finer at 0.7, and less stable at both."""
    from coverchecks.report import sources  # noqa: PLC0415

    for cell in sources.consensus_weighting():
        assert cell.unweighted < cell.weighted
        if cell.tau == 0.5:
            assert cell.unweighted_k < cell.weighted_k
        else:
            assert cell.unweighted_k > cell.weighted_k
