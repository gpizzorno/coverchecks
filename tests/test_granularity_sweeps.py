"""The DBLP granularity sweep, ten draws per target against both reference covers (criteria paper, Section 4.3).

Q_d is Q_ov's expression without the damping, scored on the partition.
"""

from __future__ import annotations

import itertools

import pytest

from coverchecks.report import sources

pytestmark = pytest.mark.skipif(
    not all((sources.RUNS / name).exists() for name in sources.GRANULARITY_SWEEPS.values()),
    reason='the granularity sweeps have not all been produced')


@pytest.mark.parametrize('sweep', ['venues', 'partition'])
def test_ten_distinct_draws_at_each_of_seven_targets(sweep: str) -> None:
    cells = sources.granularity_cells(sweep)
    assert [c.target_k for c in cells] == [5, 10, 20, 40, 60, 100, 150]
    assert all(c.graphs == 10 for c in cells)
    stems = [row['stem'] for row in sources.run(sources.GRANULARITY_SWEEPS[sweep])]
    assert len(stems) == len(set(stems)) == 70


def test_q_ov_never_peaks_on_the_three_draw_sweep() -> None:
    cells = sources.granularity_cells('published')
    assert sum(c.graphs for c in cells) == 21
    assert sum(c.peaks['Q_ov'] for c in cells) == 0


def test_q_ov_fails_on_every_venue_graph_and_all_but_one_partition_graph() -> None:
    """Q_ov peaks on none of the 70 venue graphs, and on one of the 70 partition graphs, at the least damped target."""
    assert sum(c.peaks['Q_ov'] for c in sources.granularity_cells('venues')) == 0
    partition = sources.granularity_cells('partition')
    assert [c.peaks['Q_ov'] for c in partition] == [1, 0, 0, 0, 0, 0, 0]


@pytest.mark.parametrize('sweep', list(sources.GRANULARITY_SWEEPS))
def test_the_failure_shrinks_as_the_damping_weakens(sweep: str) -> None:
    """Coarser targets have a weaker damping (a larger null ratio) and a smaller Q_ov score gap, every step."""
    cells = sources.granularity_cells(sweep)
    for finer, coarser in itertools.pairwise(reversed(cells)):
        assert coarser.null_ratio > finer.null_ratio, (finer.target_k, coarser.target_k)
        assert coarser.score_gap['Q_ov'] < finer.score_gap['Q_ov'], (finer.target_k, coarser.target_k)
    assert cells[-1].score_gap['Q_ov'] > 5 * cells[0].score_gap['Q_ov']


def test_q_d_stays_at_the_reference_where_q_ov_does_not() -> None:
    """On the partition, Q_d's median score gap stays within 0.01 of zero at every target, and Q_ov's does not."""
    for cell in sources.granularity_cells('partition'):
        assert abs(cell.score_gap['DQ']) < 0.01, cell.target_k
        assert cell.score_gap['Q_ov'] > 0.015, cell.target_k


def test_the_control_holds_on_both_references() -> None:
    """The other measures respond to granularity, peaking at the reference more often at k = 5 than at 150."""
    for sweep in ('venues', 'partition'):
        cells = sources.granularity_cells(sweep)
        for measure in ('Q_dwo', 'DQ', 'LQ'):
            assert cells[0].peaks[measure] > cells[-1].peaks[measure], (sweep, measure)


def test_an_unknown_sweep_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown sweep'):
        sources.granularity_cells('overlapping')


def test_q_ov_peaks_at_a_reference_on_one_graph_and_the_controls_only_at_five_communities() -> None:
    """Q_ov peaks at a reference on one graph of 140, and Q_d, Q_lr, and Q_dwo on most graphs at five communities only.

    From 60 communities onwards, none of the three peaks at the partition.
    """
    venues, partition = sources.granularity_cells('venues'), sources.granularity_cells('partition')
    assert sum(c.peaks['Q_ov'] for c in venues) == 0
    assert sum(c.graphs - c.peaks['Q_ov'] for c in partition) == 69
    for measure in ('Q_dwo', 'DQ', 'LQ'):
        assert partition[0].peaks[measure] > partition[0].graphs / 2, measure
        assert all(c.peaks[measure] == 0 for c in partition if c.target_k >= 60), measure
