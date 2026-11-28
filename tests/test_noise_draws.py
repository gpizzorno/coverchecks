"""Tests for the noise ladder, redrawn 30 times a level (`runs/noise_draws.json`, `scripts/eval_noise_draws.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from coverchecks import validation
from coverchecks.report import sources

ROOT = Path(__file__).resolve().parent.parent
# the four quality measures (criteria paper, Section 3.2), by the names the ladder files give them
MEASURES = ('Q_ov', 'Q_dwo', 'DQ', 'LQ')


def _records() -> dict[str, dict]:
    return {record['stem']: record for record in sources.run(sources.NOISE_DRAWS)['records']}


def test_the_file_was_drawn_under_the_package_s_rule() -> None:
    data = sources.run(sources.NOISE_DRAWS)
    assert data['draws'] == validation.NOISE_DRAWS == sources.noise_draw_count()
    assert data['resolution'] == validation.NOISE_RESOLUTION
    assert data['tolerance'] == validation.NOISE_TOLERANCE == sources.NOISE_TOLERANCE
    assert data['levels'] == [level for level in validation.NOISE_LEVELS if level > 0]


def test_every_level_s_mean_and_error_are_those_of_its_draws() -> None:
    for record in _records().values():
        for rung in record['noise']:
            for measure in record['truth']:
                entry = rung[measure]
                assert len(entry['draws']) == validation.NOISE_DRAWS, (record['stem'], measure)
                assert (entry['mean'], entry['error']) == pytest.approx(validation.mean_and_error(entry['draws']), abs=1e-15)


def test_the_report_reads_a_ladder_as_the_package_does() -> None:
    """The sources package imports nothing else from `coverchecks`, so its copy of the rule is checked here."""
    readings = sources.noise_readings()
    data = sources.run(sources.NOISE_DRAWS)
    assert len(readings) == sum(len(record['truth']) for record in data['records'])
    for record in data['records']:
        for measure, reference in record['truth'].items():
            profile = [(rung['level'], rung[measure]['mean'], rung[measure]['error']) for rung in record['noise']]
            expected = validation.first_resolved_rise(reference, profile, resolution=data['resolution'])
            reading = readings[record['stem'], measure]
            assert reading.first_rise == expected, (record['stem'], measure)
            assert reading.falls == (expected is None)


def _deposited_ladders() -> list[tuple[str, dict, tuple[str, ...]]]:
    """Return every single-draw noise ladder as its file, its row, and the measures read from it."""
    ladders = []
    for family in ('lfr', 'sbm'):
        for row in sources._ladder_rows(family, published_only=False):  # noqa: SLF001
            measures = MEASURES if row['overlap_pct'] == 0 else MEASURES[:2]
            ladders.append((family, row, measures))
    for name, measures in ((sources.EQ_LADDERS, sources.EQ_MEASURES), (sources.LAZAR_LADDERS, ('Lazar',)),
                           (sources.LOGISTIC_LADDERS, ('Q_ov_logistic',)), (sources.QDS_LADDERS, ('Q_ds_ov',))):
        ladders.extend((name, row, tuple(measures)) for row in sources.run(name)['records'])
    return ladders


def test_draw_zero_is_the_ladder_each_file_deposited() -> None:
    """Every graph and measure whose noise ladder the report reads is in the redraw, with draw zero as its ladder."""
    records = _records()
    ladders = _deposited_ladders()
    assert len({row['stem'] for _, row, _ in ladders}) == len(records) == 730
    for name, row, measures in ladders:
        record = records[row['stem']]
        for measure in measures:
            assert record['truth'][measure] == pytest.approx(row['truth'][measure], abs=1e-9), (name, row['stem'], measure)
            deposited = {rung['level']: rung[measure] for rung in row['noise'] if rung['level'] > 0}
            first = {rung['level']: rung[measure]['draws'][0] for rung in record['noise']}
            assert first == pytest.approx(deposited, abs=1e-9), (name, row['stem'], measure)


def test_no_measure_of_the_paper_rises_on_any_planted_graph() -> None:
    """No ladder of the four measures rises, even unresolved, on any planted graph (criteria paper, Section 4.2)."""
    readings = sources.noise_readings()
    weakest = []
    for family in ('lfr', 'sbm'):
        for row in sources._ladder_rows(family, published_only=False):  # noqa: SLF001
            for measure in MEASURES if row['overlap_pct'] == 0 else MEASURES[:2]:
                reading = readings[row['stem'], measure]
                assert reading.falls
                assert reading.weakest_step > 0, (row['stem'], measure)
                assert not reading.above_reference
                weakest.append(reading.weakest_step)
    assert len(weakest) == 2 * 720 + 2 * 180
    assert f'{min(weakest):.1f}' == '1.4'


def test_the_lazar_measure_still_rises_on_every_graph() -> None:
    """Averaging the draws removes the rises due to chance but not this one, which belongs to the measure."""
    readings = sources.noise_readings()
    rows = sources.run(sources.LAZAR_LADDERS)['records']
    assert all(not readings[row['stem'], 'Lazar'].falls for row in rows)
    assert max(readings[row['stem'], 'Lazar'].weakest_step for row in rows) < -validation.NOISE_RESOLUTION
    assert sources.lazar_example()[1:] == (len(rows), len(rows))


def test_one_draw_a_level_gives_a_count_that_depends_on_the_draw() -> None:
    """Read one at a time, the 30 draws put a rise under Q_ov on five to 28 of the 720 planted graphs.

    The graphs differ from draw to draw (criteria paper, Section 4.2).
    """
    stems = [row['stem'] for family in ('lfr', 'sbm') for row in sources._ladder_rows(family, published_only=False)]  # noqa: SLF001
    per_draw, above = sources.single_draw_noise('Q_ov', stems)
    assert len(per_draw) == validation.NOISE_DRAWS
    assert per_draw[0] == 15, 'draw 0 is the ladder the criteria paper first read: 15 of the 720 graphs'
    assert (min(per_draw), max(per_draw)) == (5, 28)
    assert above == (('r05_sbm_mu80_on500_om2', 0.1),), 'one drawn cover of 129,600 beats the planted cover'
    assert sources.single_draw_noise('Q_dwo', stems)[0][0] == 16
    with pytest.raises(sources.MissingResultError, match='of the 1 graphs asked for'):
        sources.single_draw_noise('Q_ov', ['no_such_graph'])


def test_the_package_reproduces_a_deposited_level() -> None:
    """On one graph of the committed suite, the public draws scored by Q_ov reproduce the deposited draws."""
    path = ROOT / 'data' / 'lfr-benchmarks' / 'lfr_mu30_on100_om2.json.gz'
    if not path.exists():
        pytest.skip('the planted suite is not here')  # ty: ignore[too-many-positional-arguments]
    from coverchecks.benchmarks.lfr import load_lfr  # noqa: PLC0415
    from coverchecks.metrics.overlapping_modularity import modularity_ov  # noqa: PLC0415

    benchmark = load_lfr(path)
    nodes = sorted(benchmark.graph.nodes())
    scores: dict[float, list[float]] = {}
    for level, _, cover in validation.noise_draws(benchmark.ground_truth, nodes, (0.1, 1.0)):
        scores.setdefault(level, []).append(modularity_ov(benchmark.graph, cover))
    record = _records()['lfr_mu30_on100_om2']
    for rung in record['noise']:
        if rung['level'] in scores:
            assert scores[rung['level']] == pytest.approx(rung['Q_ov']['draws'], abs=1e-9)
