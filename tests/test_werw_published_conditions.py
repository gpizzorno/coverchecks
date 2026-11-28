"""Tests for the replication of WERW-Kpath under De Meo et al.'s own conditions."""

from __future__ import annotations

import json
from pathlib import Path

from coverchecks.report import sources

C10 = Path('runs') / sources.WERW_REPLICATION_DIR


def test_the_comparison_paper_reads_the_undirected_rerun_and_never_the_first_run() -> None:
    """Every record ran on `oslom_undir`, since `oslom_dir` invents overlap on undirected graphs without weights."""
    assert sources.WERW_REPLICATION_DIR == 'c10_undir'
    binaries = {record['oslom_binary'] for path in C10.glob('werw_*.json')
                for record in json.loads(path.read_text())['records']}
    assert binaries == {'oslom_undir'}


def test_every_mixing_parameter_holds_the_whole_design() -> None:
    """Each mixing value has 240 graphs, ten in each of the 24 parameter sets.

    A parameter set crosses four (gamma, beta) pairs, three mean degrees, and two community-size ranges.
    """
    rows = sources.werw_replication()
    assert [row.mu for row in rows] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert {row.graphs for row in rows} == {240}
    cells = {json.dumps(json.loads(path.read_text())['cell'], sort_keys=True) for path in C10.glob('werw_*.json')}
    assert len(cells) == 4 * 3 * 2


def test_the_published_gain_does_not_replicate() -> None:
    """At mu = 0.6, where De Meo et al. reported their only extremely significant gain, every weighting loses."""
    top = sources.werw_replication()[-1]
    assert top.mu == 0.6
    for arm in sources.WERW_REPLICATION_ARMS[1:]:
        gains, losses = top.versus_none[arm]
        assert top.nmi[arm] < top.nmi['none'], arm
        assert losses > 5 * gains, arm


def test_the_scheme_never_beats_weights_that_carry_nothing() -> None:
    rows = sources.werw_replication()
    assert all(row.nmi['werw'] <= row.nmi['constant'] for row in rows)
    gains, losses = map(sum, zip(*(row.werw_versus_constant for row in rows), strict=True))
    assert losses > gains
