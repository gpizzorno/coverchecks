"""Module for reading run times across sizes and densities."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import FAMILY_METHODS, PRODUCERS, MissingResultError, run

PRODUCERS['timing_hosts.json'] = 'python scripts/collect_timing_hosts.py'
TIMING_LARGE_FILES = tuple(
    f'c15/timing_{name}_{rung}.json'
    for name in ('leiden', 'slpa', 'egosplitting', 'cddawn', 'oslom')
    for rung in (
        '100k',
        '200k',
        *(('500k_s42', '500k_s43', '500k_s44') if name == 'oslom' else ('500k',)),
        'k10',
        'k30',
        'k60',
    )
)
# calibration measurements
TIMING_CALIBRATION_FILES = tuple(
    f'c15cal/timing_oslom_{rung}.json'
    for rung in ('200k_s42', '200k_s43', '200k_s44', '500k_s42', '500k_s43', '500k_s44', 'k60')
)
FAMILY_TIMING_SLUGS = {'CPMd': 'cpmd', 'link communities': 'linkcomm'}
FAMILY_TIMING_LADDERS = tuple(f'c20/timing_{slug}.json' for slug in FAMILY_TIMING_SLUGS.values())
FAMILY_TIMING_FILES = tuple(
    f'c20/timing_{slug}_{rung}.json'
    for slug in FAMILY_TIMING_SLUGS.values()
    for rung in (
        '100k',
        '200k',
        '500k',
        'k10',
        'k30',
        *(
            ('k60_s42', 'k60_s43', 'k60_s44', 'k60_50k_s42', 'k60_50k_s43', 'k60_50k_s44')
            if slug == 'cpmd'
            else ('k60',)
        ),
    )
)
CODA_TIMING_FILES = (
    'c24/timing_coda.json',
    *(f'c24/timing_coda_{rung}.json' for rung in ('100k', '200k', '500k', 'k10', 'k30', 'k60')),
)
FAMILY_TIMING_CALIBRATION_FILES = tuple(f'c20cal/timing_cpmd_k60_s{seed}.json' for seed in (42, 43, 44))
TIMING_LADDER_DEGREE = 15
TIMING_DEGREES = {'scale_k10_': 10, 'scale_k30_': 30, 'scale_k60_': 60}
TIMING_LARGE_SIZES = (100_000, 200_000, 500_000)
TIMING_DENSITY_SIZES = (10_000, 50_000)
SELECTED_TIMING_FILES = (
    'l58/timing_ego_leiden_f10_r150.json',
    'l58/timing_ego_leiden_f10_r125.json',
    'l58/timing_ego_leiden_f10_r75.json',
    'l58/timing_oslom_t02_cp07.json',
)

for _name in TIMING_LARGE_FILES:
    PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_timing_ladder.sh   (one job per file)'

for _name in TIMING_CALIBRATION_FILES:
    PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_timing_calibration.sh   (one job per file)'

for _name in (*FAMILY_TIMING_LADDERS, *FAMILY_TIMING_FILES):
    PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_timing_families.sh   (one job per file)'

for _name in CODA_TIMING_FILES:
    PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_timing_coda.sh   (one job per file)'

# CoDA's files join the families' after both are registered, each under the script that writes it
FAMILY_TIMING_LADDERS = (*FAMILY_TIMING_LADDERS, CODA_TIMING_FILES[0])
FAMILY_TIMING_FILES = (*FAMILY_TIMING_FILES, *CODA_TIMING_FILES[1:])

for _seed, _name in zip((42, 43, 44), FAMILY_TIMING_CALIBRATION_FILES, strict=True):
    PRODUCERS[_name] = (
        'sbatch -p shared -t 3-00:00 --mem-per-cpu=80G scripts/slurm/script.sbatch scripts/eval_timing.py --large '
        f'--prefix scale_k60_ --sizes 10000 --methods CPMd --seeds {_seed} --timeout 255600 --resume --out runs/{_name}'
    )

for _name in SELECTED_TIMING_FILES:
    PRODUCERS[_name] = 'bash configs/realdata/SUBMIT_timing_selected.sh   (one job per file)'


@dataclass(frozen=True)
class Timing:
    """A method's wall-clock time across the size ladder, and its growth exponent."""

    method: str
    # node counts, ascending, the same for every method
    sizes: tuple[int, ...]
    # median seconds per run at each size, aligned to :attr:`sizes`
    seconds: tuple[float, ...]
    seeds: int
    # least-squares slope of log(seconds) on log(n)
    exponent: float
    # the fit's R^2
    r_squared: float
    # runs that hit the ceiling
    timed_out: int


def _log_log_slope(sizes: Sequence[int], seconds: Sequence[float]) -> tuple[float, float]:
    r"""Fit log(seconds) against log(size) and return the slope and its coefficient of determination.

    Arguments:
        sizes: node counts, ascending.
        seconds: the matching median wall clock.

    Returns:
        The exponent and the \(R^2\) of the fit.

    """
    xs = [math.log(size) for size in sizes]
    ys = [math.log(value) for value in seconds]
    mean_x, mean_y = fmean(xs), fmean(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sum((x - mean_x) ** 2 for x in xs)
    intercept = mean_y - slope * mean_x
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    total = sum((y - mean_y) ** 2 for y in ys)
    return slope, 1.0 - residual / total


def timings() -> list[Timing]:
    """Return each method's measured cost ladder, ordered by cost at the largest size from the cheapest.

    Returns:
        One :class:`Timing` per method.

    Raises:
        MissingResultError: if the ladder is ragged, with a method missing a size.

    """
    rows = [*run('timing.json'), *(row for name in present(FAMILY_TIMING_LADDERS) for row in run(name))]
    sizes = tuple(sorted({int(row['n_nodes']) for row in rows}))
    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for row in rows:
        grouped.setdefault(row['method'], {}).setdefault(int(row['n_nodes']), []).append(row)
    measured = []
    for method, ladder in grouped.items():
        if tuple(sorted(ladder)) != sizes:
            missing = sorted(set(sizes) - set(ladder))
            msg = (
                f'timing.json has no {method} row at n = {missing}. The cost table compares '
                'methods at identical sizes on identical graphs. A ragged ladder would put a '
                'method that was not measured beside ones that were. Re-run '
                f'{PRODUCERS["timing.json"]}'
            )
            raise MissingResultError(msg)
        seconds = tuple(median([float(r['seconds']) for r in ladder[size]]) for size in sizes)
        exponent, r_squared = _log_log_slope(sizes, seconds)
        measured.append(
            Timing(
                method=method,
                sizes=sizes,
                seconds=seconds,
                seeds=min(len(ladder[size]) for size in sizes),
                exponent=exponent,
                r_squared=r_squared,
                timed_out=sum(bool(r['timed_out']) for size in sizes for r in ladder[size]),
            ),
        )
    return sorted(measured, key=lambda t: t.seconds[-1])


def present(names: Sequence[str]) -> tuple[str, ...]:
    """Return the result files of `names` that exist under ``runs/``, in order."""
    return tuple(name for name in names if (core.RUNS / name).exists())


@dataclass(frozen=True)
class TimingCell:
    """A method's median wall-clock time on one graph of the extended timing ladder, and its node series."""

    method: str
    stem: str
    n_nodes: int
    n_edges: int
    # the average degree requested, :data:`TIMING_LADDER_DEGREE` on the size rungs and 10, 30, or 60 on the density ones
    degree: int
    # realized edges per node, short of the requested degree
    mean_degree: float
    realised_mu: float
    # the median over seeds
    seconds: float
    seeds: int
    # the node series used by every seed
    series: str
    # the jobs that timed the seeds
    jobs: tuple[int, ...]
    timed_out: int
    # the longest limit any seed ran under, in seconds
    timeout: int


def node_series(host: str) -> str:
    """Return the series of a cluster node."""
    match = re.match(r'([a-z]+\d+[a-z]+)', host)
    if match is None:
        msg = f'{host!r} does not name a series of node'
        raise ValueError(msg)
    return match.group(1)


def ladder_series() -> str:
    """Return the one node series used by the original ladder.

    Raises:
        ValueError: if it ran on two.

    """
    found = {node_series(host) for host in ladder_nodes()}
    if len(found) != 1:
        msg = f'the original timing ladder ran on {sorted(found)}, so the timing table would mix machines'
        raise ValueError(msg)
    return found.pop()


def timing_cells() -> list[TimingCell]:
    """Return every measurement of the extended timing ladder and of its calibration.

    There is one per method, graph, and node series, so a measurement timed again by the calibration appears twice.

    Raises:
        MissingResultError: if a timing file and the host record disagree about its rows.
        ValueError: if one campaign's seeds of a measurement ran on two node series, or one was timed twice on a series.

    """
    hosts = run('timing_hosts.json')
    grouped: dict[tuple[str, str, bool], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    calibration = (*TIMING_CALIBRATION_FILES, *present(FAMILY_TIMING_CALIBRATION_FILES))
    for name in (*TIMING_LARGE_FILES, *calibration, *present(FAMILY_TIMING_FILES)):
        rows, entries = run(name), hosts['cells'].get(name, [])
        if [(r['method'], r['stem'], r['seed']) for r in rows] != [
            (e['method'], e['stem'], e['seed']) for e in entries
        ]:
            msg = f'{name} and timing_hosts.json disagree. Re-run {PRODUCERS["timing_hosts.json"]}'
            raise MissingResultError(msg)
        for row, entry in zip(rows, entries, strict=True):
            grouped.setdefault((row['method'], row['stem'], name in calibration), []).append((row, entry))
    cells: dict[tuple[str, str, str], TimingCell] = {}
    for (method, stem, _), pairs in grouped.items():
        series = {entry['series'] for _, entry in pairs}
        if len(series) != 1:
            msg = f'{method} on {stem} was timed on two series of node, {sorted(series)}'
            raise ValueError(msg)
        on = series.pop()
        if (method, stem, on) in cells:
            msg = f'{method} on {stem} was timed twice on {on}'
            raise ValueError(msg)
        graph = hosts['graphs'][stem]
        prefix = next((p for p in TIMING_DEGREES if stem.startswith(p)), None)
        cells[(method, stem, on)] = TimingCell(
            method=method,
            stem=stem,
            n_nodes=int(graph['n_nodes']),
            n_edges=int(graph['n_edges']),
            degree=TIMING_DEGREES[prefix] if prefix else TIMING_LADDER_DEGREE,
            mean_degree=int(graph['n_edges']) / int(graph['n_nodes']),
            realised_mu=float(graph['realised_mu']),
            seconds=median(float(row['seconds']) for row, _ in pairs),
            seeds=len(pairs),
            series=on,
            jobs=tuple(sorted({int(entry['job']) for _, entry in pairs})),
            timed_out=sum(bool(row['timed_out']) for row, _ in pairs),
            timeout=max(int(row['timeout']) for row, _ in pairs),
        )
    return list(cells.values())


def _ladder_cells() -> list[TimingCell]:
    """Return the measurements timed on the original ladder's series."""
    series = ladder_series()
    every = timing_cells()
    kept = [cell for cell in every if cell.series == series]
    missing = {(c.method, c.stem) for c in every} - {(c.method, c.stem) for c in kept}
    if missing:
        msg = f'{len(missing)} cells were never timed on {series}, e.g. {sorted(missing)[0]}'
        raise MissingResultError(msg)
    return kept


def timing_sizes() -> dict[str, dict[int, TimingCell]]:
    """Return each method's size rungs above 50,000 nodes, in the original ladder's order and on its node series."""
    order = [t.method for t in timings()]
    found: dict[str, dict[int, TimingCell]] = {method: {} for method in order}
    for cell in _ladder_cells():
        if cell.degree == TIMING_LADDER_DEGREE:
            found[cell.method][cell.n_nodes] = cell
    for method, rungs in found.items():
        if tuple(sorted(rungs)) != TIMING_LARGE_SIZES:
            msg = f'{method} lacks a size rung: has {sorted(rungs)}, needs {list(TIMING_LARGE_SIZES)}'
            raise MissingResultError(msg)
    return found


def timing_density() -> dict[str, dict[tuple[int, int], TimingCell]]:
    """Return each method's density rungs on the ladder's node series, keyed by (nodes, requested degree)."""
    order = [t.method for t in timings()]
    found: dict[str, dict[tuple[int, int], TimingCell]] = {method: {} for method in order}
    for cell in _ladder_cells():
        if cell.degree != TIMING_LADDER_DEGREE:
            found[cell.method][(cell.n_nodes, cell.degree)] = cell
    wanted = {(n, d) for n in TIMING_DENSITY_SIZES for d in TIMING_DEGREES.values()}
    small, large = TIMING_DENSITY_SIZES
    for method, rungs in found.items():
        if method in FAMILY_METHODS:
            # a larger measurement left unrun behind a smaller one that timed out on every seed is not a gap
            censored = {(large, d) for (n, d), cell in rungs.items() if n == small and cell.timed_out == cell.seeds}
            if set(rungs) | censored == wanted:
                continue
        if set(rungs) != wanted:
            msg = f'{method} lacks a density rung: has {sorted(rungs)}'
            raise MissingResultError(msg)
    return found


@dataclass(frozen=True)
class TimingCalibration:
    """A measurement timed on both node series, the original ladder's and the second."""

    method: str
    stem: str
    n_nodes: int
    degree: int
    ladder: TimingCell
    other: TimingCell

    @property
    def ratio(self) -> float:
        """Return the second series' median over the ladder series', which is below 1 where the second is faster."""
        return self.other.seconds / self.ladder.seconds


def timing_calibration() -> list[TimingCalibration]:
    """Return every measurement timed on both node series, from the smallest.

    Raises:
        ValueError: if a measurement's two timings ran over different seeds.

    """
    series = ladder_series()
    by_cell: dict[tuple[str, str], dict[bool, TimingCell]] = {}
    for cell in timing_cells():
        by_cell.setdefault((cell.method, cell.stem), {})[cell.series == series] = cell
    pairs = []
    for (method, stem), cells in by_cell.items():
        if len(cells) == 2:  # noqa: PLR2004
            ladder, other = cells[True], cells[False]
            if ladder.seeds != other.seeds:
                msg = f'{method} on {stem}: {ladder.seeds} seeds on one series and {other.seeds} on the other'
                raise ValueError(msg)
            pairs.append(TimingCalibration(method, stem, ladder.n_nodes, ladder.degree, ladder, other))
    return sorted(pairs, key=lambda p: (p.degree, p.n_nodes))


def density_exponents() -> dict[str, dict[int, float]]:
    """Return each method's growth exponent from 10,000 to 50,000 nodes at each requested degree.

    Each exponent compares two measurements timed in one job. A pair with its larger graph reaching the time limit on
    every seed is censored and has no exponent.

    Raises:
        ValueError: if the two measurements of an exponent did not come from one job.

    """
    small, large = TIMING_DENSITY_SIZES
    exponents: dict[str, dict[int, float]] = {}
    for method, rungs in timing_density().items():
        for degree in TIMING_DEGREES.values():
            if (large, degree) not in rungs:
                continue
            a, b = rungs[(small, degree)], rungs[(large, degree)]
            if b.timed_out == b.seeds:
                continue
            if a.jobs != b.jobs or len(a.jobs) != 1:
                msg = f'{method} at degree {degree}: the two sizes were timed in jobs {a.jobs} and {b.jobs}'
                raise ValueError(msg)
            exponents.setdefault(method, {})[degree] = math.log(b.seconds / a.seconds) / math.log(b.n_nodes / a.n_nodes)
    return exponents


def ladder_nodes() -> dict[str, set[tuple[str, int]]]:
    """Return the original ladder's measurements by the node that timed them, as host -> {(method, nodes)}."""
    nodes: dict[str, set[tuple[str, int]]] = {}
    cells = run('timing_hosts.json')['cells']
    for name in ('timing.json', *present(FAMILY_TIMING_LADDERS)):
        for entry in cells[name]:
            nodes.setdefault(entry['host'], set()).add((entry['method'], int(entry['n_nodes'])))
    return nodes
