"""Tests of the weighted suite's realized weight mixing.

`weight_mu` is a contrast parameter held at 0.3 on every graph, not the channel's mixing. The weighted view shows a
method the external share of total weight, measured on the built graph.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverchecks.report import sources


def test_the_emitter_reads_every_realisation() -> None:
    """Ten realizations of 16 graphs, and the first realization alone inside the block."""
    assert len(sources.weight_channels()) == 160
    with sources.first_realisation():
        assert len(sources.weight_channels()) == 16


@pytest.mark.deposit
def test_the_emitter_reads_k1s_recorded_values() -> None:
    """The planted index carries the suite indexes' own fields, value for value, on every realization.

    The suite indexes are read from `data/`, where only the base realization's ships, so the test skips without the
    ten-realization pool from the deposit.
    """
    base, replicates = sources.PLANTED_FAMILIES['weighted']
    indexes = [Path('data') / base, *sorted(Path('data').glob(replicates))]
    if len(indexes) == 1 or not all(index.exists() for index in indexes):
        pytest.skip('the weighted suite indexes of all ten realisations are deposited, not shipped; fetch them')  # ty: ignore[too-many-positional-arguments]
    recorded = {row['stem']: row for index in indexes for row in json.loads(index.read_text())}
    for w in sources.weight_channels():
        assert w.realised_weight_mu == recorded[w.stem]['realised_weight_mu']
        assert w.weight_contrast == recorded[w.stem]['weight_contrast']


def test_the_assessments_ranges_are_reproduced() -> None:
    """The ranges of realized weight mixing and of contrast on the first realization are reproduced."""
    with sources.first_realisation():
        channels = sources.weight_channels()
    assert (min(w.realised_weight_mu for w in channels), max(w.realised_weight_mu for w in channels)) == (0.1792, 0.4242)
    assert (min(w.weight_contrast for w in channels), max(w.weight_contrast for w in channels)) == (2.2514, 2.4738)
    assert {w.weight_mu for w in channels} == {0.3}, 'a contrast parameter, not the realised mixing'


def test_the_weighted_view_is_less_mixed_than_the_topology_on_every_graph() -> None:
    """On every graph of the suite the weights separate the planted communities more clearly than the topology."""
    channels = sources.weight_channels()
    assert all(w.weight_advantage > 0.1 for w in channels)
    with sources.first_realisation():
        assert all(w.weight_advantage > 0.15 for w in sources.weight_channels())
    at_six = [w for w in channels if w.requested_mu == 0.6]
    assert all(w.realised_weight_mu < sources.DETECTABLE_MU < w.realised_mu for w in at_six)


def test_the_unweighted_arm_wins_at_mu_six_though_the_weights_separate_better() -> None:
    """The weights carry more signal there than the edges, and passing them still costs."""
    at_six = [w for w in sources.weight_channels() if w.requested_mu == 0.6]
    assert sum(w.unweighted for w in at_six) > sum(w.weighted for w in at_six)
    with sources.first_realisation():
        first = [w for w in sources.weight_channels() if w.requested_mu == 0.6]
    unweighted = sum(w.unweighted for w in first) / len(first)
    weighted = sum(w.weighted for w in first) / len(first)
    assert (round(unweighted, 3), round(weighted, 3)) == (0.683, 0.656)
