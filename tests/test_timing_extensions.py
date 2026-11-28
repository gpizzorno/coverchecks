"""Tests for the timing ladder beyond 50,000 nodes and across density, and for the nodes that measured it."""

from __future__ import annotations

import importlib.util
import json
import re
import tarfile
from pathlib import Path

import pytest

from coverchecks import cover_store
from coverchecks.report import sources
from coverchecks.report.comparison.tables import timing_density, timing_large

ROOT = Path(__file__).resolve().parents[1]

_SPEC = importlib.util.spec_from_file_location('collect_timing_hosts', ROOT / 'scripts' / 'collect_timing_hosts.py')
assert _SPEC is not None
assert _SPEC.loader is not None
collector = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(collector)


@pytest.fixture(scope='module')
def script_logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the jobs' script logs: the repository's own, or else the deposit's, unpacked."""
    here = ROOT / 'logs'
    if any(here.glob('script_*.out')):
        return here
    archive = next(iter(sorted(cover_store.deposit_root().rglob('logs.tar.gz'))), None)
    if archive is None:
        reason = 'the script logs are in the deposit (not on this machine)'
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments]
    folder = tmp_path_factory.mktemp('logs')
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if re.fullmatch(r'script_\d+\.out', m.name)]
        tar.extractall(folder, members=members, filter='data')
    return folder


@pytest.mark.deposit
def test_every_timing_row_is_attributed_to_the_node_its_log_names(script_logs: Path) -> None:
    """The host record is reproducible from the jobs' logs, row for row."""
    recorded = json.loads((ROOT / 'runs' / 'timing_hosts.json').read_text())['cells']
    assert collector.collect(ROOT / 'runs', script_logs) == recorded
    families = {*sources.present(sources.FAMILY_TIMING_LADDERS), *sources.present(sources.FAMILY_TIMING_FILES),
                *sources.present(sources.FAMILY_TIMING_CALIBRATION_FILES)}
    # CoDA's timings under `c24/` are collected with the rest and read by no table
    coda = {name for name in recorded if name.startswith('c24/')}
    # Infomap's ladders under `c29/` and `c34/` (the second with the published walk) are collected and read by no table
    # the selected settings under `l58/` are read by `sources.selected_timings`, all but the components setting,
    # which no graph selects
    infomap = {name for name in recorded if name.startswith(('c29/', 'c34/'))}
    selected = {name for name in recorded if name.startswith('l58/')}
    assert set(sources.SELECTED_TIMING_FILES) < selected
    assert set(recorded) == {'timing.json', *sources.TIMING_LARGE_FILES, *sources.TIMING_CALIBRATION_FILES,
                             *families, *coda, *infomap, *selected}


def test_the_original_ladder_ran_on_one_series_and_a_second_node_only_for_oslom_at_the_top() -> None:
    """The original ladder ran on one node series.

    OSLOM's measurement at 50,000 nodes ran on a second node, and the two families' ladder on a third.
    """
    nodes = sources.ladder_nodes()
    assert sources.ladder_series() == 'holy7c'
    second = [cells for cells in nodes.values() if len(cells) < max(len(c) for c in nodes.values())]
    # the two families timed their ladder in one job, on one node of the same series
    families = {(m, n) for m in sources.FAMILY_METHODS for n in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000)}
    assert sorted(second, key=len) == [{('OSLOM', 50_000)}, families]


def test_no_cell_mixes_series_and_only_cpmds_densest_cell_timed_out() -> None:
    """Every rung is timed once on the ladder's series, and the five calibrated measurements once more on the second.

    The two families add their rungs. CPMd at 50,000 nodes and degree 60 reached the 71-hour cap on every seed, the
    one censored measurement, and every other ran under a limit of four days.
    """
    cells = sources.timing_cells()
    rungs = len(sources.TIMING_LARGE_SIZES) + 2 * len(sources.TIMING_DEGREES)
    assert len(cells) == (5 + len(sources.FAMILY_METHODS)) * rungs + 5
    assert all(cell.seeds == 3 for cell in cells)
    assert [(c.method, c.n_nodes, c.degree, c.timed_out) for c in cells if c.timed_out] == [('CPMd', 50_000, 60, 3)]
    assert {cell.timeout for cell in cells} == {4 * 86_400, 255_600}


def test_the_tables_show_only_cells_timed_on_the_original_ladders_series() -> None:
    """No table mixes node series, and with the calibration none needs a dash.

    The measurements first timed on the second series are read from the calibration, which re-timed them on the
    ladder's.
    """
    series = sources.ladder_series()
    off = {(c.method, c.n_nodes, c.degree) for c in sources.timing_cells() if c.series != series}
    assert off == {('OSLOM', 200_000, 15), ('OSLOM', 500_000, 15), ('OSLOM', 10_000, 60), ('OSLOM', 50_000, 60),
                   ('CPMd', 10_000, 60)}  # CPMd's first timing ran on `holy8a`, re-timed on `holy7c` (`c20cal/`)
    shown = [c for rungs in sources.timing_sizes().values() for c in rungs.values()]
    shown += [c for rungs in sources.timing_density().values() for c in rungs.values()]
    assert {c.series for c in shown} == {series}
    assert r'\textemdash' not in timing_large() + timing_density()


def test_the_calibration_pairs_each_second_series_cell_with_its_retiming() -> None:
    """On the four measurements timed on both series, the second series is faster (comparison paper, Section 8)."""
    pairs = sources.timing_calibration()
    assert {(p.n_nodes, p.degree) for p in pairs} == {(200_000, 15), (500_000, 15), (10_000, 60), (50_000, 60)}
    assert all(p.ladder.series == 'holy7c' and p.other.series == 'holy8a' for p in pairs)
    assert all(0.85 < p.ratio < 1 for p in pairs)


def test_each_density_exponent_is_measured_within_one_job() -> None:
    """Both sizes behind each density exponent are timed in one job on one node, and OSLOM's exponents are steepest."""
    rungs = sources.timing_density()
    for method, cells in rungs.items():
        for degree in sources.TIMING_DEGREES.values():
            a, b = cells[(10_000, degree)], cells[(50_000, degree)]
            if b.timed_out == b.seeds:  # CPMd at degree 60 is censored, so it has no exponent
                assert (method, degree) == ('CPMd', 60)
                assert degree not in sources.density_exponents()[method]
                continue
            assert a.jobs == b.jobs, (method, degree)
            assert len(a.jobs) == 1
    exponents = sources.density_exponents()
    oslom = min(exponents['OSLOM'].values())
    assert all(oslom > value for method, by in exponents.items() if method != 'OSLOM' for value in by.values())


def test_the_rungs_reach_nearly_six_times_the_largest_network() -> None:
    """The largest rung is nearly six times the size of the unrestricted Enron graph (comparison paper, Section 10)."""
    largest = max(sources.corpora(), key=lambda corpus: corpus.nodes)
    assert largest.name == 'Enron (unrestricted)'
    assert 5.5 < max(sources.TIMING_LARGE_SIZES) / largest.nodes < 6


@pytest.mark.parametrize('host', ['holy7c24502', 'holy8a32411.cluster.example.org'])
def test_the_series_is_the_hostnames_prefix(host: str) -> None:
    assert collector.series(host) == sources.node_series(host) == host[:6]
