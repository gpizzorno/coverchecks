#!/usr/bin/env python3
"""Emit the consensus-clustering sweep configs for the cluster.

python scripts/make_consensus_configs.py --dataset advogato

"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

CONFIG_DIR = Path('configs/consensus')

# per-dataset settings: the graph, the `n_runs` ladder, the cells already done, the cores requested by a task, and
# the cost model (`seconds_per_run`, `seconds_fixed`) that sizes wall clocks
DATASETS: dict[str, dict[str, Any]] = {
    'advogato': {
        'dataset': 'advogato',
        'graph_label': 'advogato',
        'dataset_options': {},
        'n_runs': [8, 16, 32, 64, 128, 256, 512, 1024],
        'done': frozenset({8, 16, 32, 64, 128, 256}),
        'streams': 8,
        'cores': 16,
        'peak_rss_gb': 10.83,
        'seconds_per_run': {0.5: 30.0, 0.7: 20.6},
        'seconds_fixed': {0.5: 143.0, 0.7: 107.0},
        'prefix': '',
        'name': 'advogato_consensus_tau{tau}_s{stream}',
    },
    'enron': {
        'dataset': 'enron',
        'graph_label': 'enron_internal',
        'dataset_options': {'internal_only': True, 'min_weight': 1},
        'n_runs': [8, 16, 32, 64, 128, 256],
        'done': frozenset(),
        'streams': 8,
        'cores': 32,
        'measured_cores': 16,
        'peak_rss_gb': 55.95,
        'seconds_per_run': {0.5: 703.3, 0.7: 591.6},
        'seconds_fixed': {0.5: 3023.0, 0.7: 3476.0},
        'prefix': '',
        'name': 'enron_consensus_tau{tau}_s{stream}',
    },
    'email-eu-core': {
        'dataset': 'email-eu-core',
        'graph_label': 'email_eu_core',
        'dataset_options': {},
        'n_runs': [8, 16, 32, 64, 128, 256, 512, 1024],
        'done': frozenset(),
        'streams': 8,
        'cores': 16,
        'seconds_per_run': {0.5: 20.0, 0.7: 10.0},
        'seconds_fixed': {0.5: 120.0, 0.7: 60.0},
        'peak_rss_gb': 7.13,  # measured: worst of 128 cells at 16 cores
        'prefix': '',
        'name': 'euemail_consensus_tau{tau}_s{stream}',
    },
    **{
        f'lfr-mu{mu}-on300': {
            'dataset': f'lfr:lfr_mu{mu}_on300_om2',
            'graph_label': f'lfr_mu{mu}_on300_om2',
            'dataset_options': {},
            'n_runs': [8, 16, 32, 64, 128, 256, 512, 1024],
            'done': frozenset(),
            'streams': 8,
            'cores': 16,
            'seconds_per_run': {0.5: 10.0, 0.7: 5.0},
            'seconds_fixed': {0.5: 60.0, 0.7: 30.0},
            'peak_rss_gb': 7.87,  # measured: worst of the 384 cells of all three graphs
            'prefix': '',
            'name': f'lfr{mu}_consensus_tau{{tau}}_s{{stream}}',
        }
        for mu in (30, 50, 60)
    },
}

# 0.5 is Lancichinetti and Fortunato's setting for OSLOM
# 0.7 is cheaper (a sparser consensus graph) and tests whether a
# stricter threshold settles the procedure faster
TAUS = [0.5, 0.7]
STREAMS = 4
MAX_ITERATIONS = 3

# the per-call OSLOM limit exported by the printed submission lines (`coverchecks.cluster.methods.stream_timeout`)
STREAM_TIMEOUT_SECONDS = 86400

# OSLOM -r/-hr per base run; mirrors `_OslomStreamDetector.DEFAULT_BASE_RUNS`
BASE_RUNS = 3


def _task_hours(n_runs: int, tau: float, spec: dict[str, Any]) -> float:
    """Return the wall hours for one combination on this dataset's cores, from its cost model."""
    speedup = spec['cores'] / spec.get('measured_cores', spec['cores'])
    per_run = spec['seconds_per_run'][tau] / speedup
    return (spec['seconds_fixed'][tau] + per_run * n_runs) / 3600


def _done(spec: dict[str, Any], stream: int) -> frozenset[int]:
    """Return the `n_runs` cells already completed on one stream."""
    return spec['done'] if stream < spec.get('done_streams', STREAMS) else frozenset()


def _stream_hours(n_runs: int, tau: float, spec: dict[str, Any]) -> float:
    """Return the core-hours for one combination."""
    return _task_hours(n_runs, tau, spec) * spec['cores']


def _walltime(hours: float) -> str:
    """Pick a wall clock with headroom that widens as the estimate gets more extrapolated."""
    if hours > 72:  # noqa: PLR2004
        return '14-00:00'
    if hours > 36:  # noqa: PLR2004
        return '7-00:00'
    if hours > 12:  # noqa: PLR2004
        return '2-00:00'
    if hours > 6:  # noqa: PLR2004
        return '1-00:00'
    if hours > 3:  # noqa: PLR2004
        return '0-12:00'
    return '0-08:00'


def submit_lines(spec: dict[str, Any], config_dir: Path) -> list[str]:
    """Return the plan and submission commands for one dataset, one array per wall-clock tier."""
    n_runs_all = spec['n_runs']
    prefix, cores = spec['prefix'], spec['cores']
    streams = spec.get('streams', STREAMS)
    # streams that share a completed-cell set are submitted together
    groups: dict[frozenset[int], list[int]] = {}
    for stream in range(streams):
        groups.setdefault(_done(spec, stream), []).append(stream)
    lines = [
        '#!/bin/bash',
        'set -euo pipefail',
        '',
        f'for c in {config_dir}/{spec["name"].format(tau="*", stream="*")}.yaml; do',
        '  n=$(basename "$c" .yaml)',
        f'  python -m coverchecks.cluster plan --config "$c" --run-dir "runs/{prefix}$n"',
        'done',
        '',
    ]
    for tau in TAUS:
        for done, members in groups.items():
            tiers: dict[str, list[int]] = {}
            for index, n_runs in enumerate(n_runs_all, start=1):
                if n_runs not in done:
                    tiers.setdefault(_walltime(_task_hours(n_runs, tau, spec)), []).append(index)
            for walltime, indices in tiers.items():
                partition = '-p intermediate ' if walltime in ('7-00:00', '14-00:00') else ''
                array = ','.join(str(i) for i in indices)
                name = spec['name'].format(tau=int(tau * 100), stream='$s')
                lines += [
                    f'for s in {" ".join(str(s) for s in members)}; do',
                    (
                        f'  sbatch --array={array} -c {cores} {_memory_option(spec)}-t {walltime} {partition}'
                        f'--export=ALL,COVERCHECKS_OSLOM_TIMEOUT={STREAM_TIMEOUT_SECONDS},'
                        f'COVERCHECKS_CONSENSUS_RETAIN=runs/{prefix}{name}/iterations '
                        f'scripts/slurm/sweep.sbatch "runs/{prefix}{name}"'
                    ),
                    'done',
                ]
    return lines


# requested memory over the measured peak
PEAK_HEADROOM = 1.5


def _memory_option(spec: dict[str, Any]) -> str:
    """Return the sbatch memory override for a dataset, or nothing to keep `sweep.sbatch`'s 8G per core."""
    if 'peak_rss_gb' in spec:
        per_cpu_mb = math.ceil(PEAK_HEADROOM * spec['peak_rss_gb'] * 1024 / spec['cores'])
        return f'--mem-per-cpu={per_cpu_mb}M '
    return f'--mem-per-cpu={spec["mem_per_cpu"]} ' if 'mem_per_cpu' in spec else ''


# inserted into a rerun's run-directory names: `advogato_undir_consensus_tau50_s0`
UNDIR_TAG = '_undir'
# a rerun's wall clock over the slowest published run of the same cell
RERUN_HEADROOM = 1.5
# wall-clock tiers on `shared`
SHARED_TIERS = ((8, '0-08:00'), (12, '0-12:00'), (24, '1-00:00'), (48, '2-00:00'), (72, '3-00:00'))


def undirected_spec(
    dataset: str,
    max_runs: int | dict[float, int] | None = None,
    taus: list[float] | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Return a dataset's settings for the rerun with `oslom_undir`: new names, the same design.

    Arguments:
        dataset: a key of :data:`DATASETS`.
        max_runs: stop the ladder here (Enron's is cut for cost): one cap for every threshold, or a
            cap per threshold (a threshold missing from it keeps its whole ladder). None keeps all.
        taus: the thresholds to run. None keeps both.
        tag: a campaign tag inserted into the run-directory names.

    Returns:
        A copy of the dataset's settings with the rerun's name, ladders, and thresholds, nothing done.

    """
    spec = dict(DATASETS[dataset])
    spec['published'] = spec['name']
    spec['name'] = spec['name'].replace('_consensus_', f'{UNDIR_TAG}_consensus_')
    if tag:
        spec['published'] = spec['name']
        spec['name'] = spec['name'].replace('_consensus_', f'_{tag}_consensus_')
    spec['done'] = frozenset()
    spec['taus'] = list(taus) if taus else list(TAUS)
    caps = max_runs if isinstance(max_runs, dict) else dict.fromkeys(spec['taus'], max_runs)
    spec['n_runs_by_tau'] = {
        tau: [n for n in spec['n_runs'] if caps.get(tau) is None or n <= caps[tau]] for tau in spec['taus']
    }
    # the longest ladder
    spec['n_runs'] = max(spec['n_runs_by_tau'].values(), key=len)
    spec['undirected'] = True
    return spec


def ladder(spec: dict[str, Any], tau: float) -> list[int]:
    """Return the `n_runs` ladder run at one threshold: a rerun may cut it per threshold."""
    return spec.get('n_runs_by_tau', {}).get(tau, spec['n_runs'])


Hours = dict[tuple[float, int], list[float]]


def _cell_hours(pattern: str, runs_dir: Path) -> Hours:
    """Return the wall hours of every stream of each `(tau, n_runs)` cell under one run-name pattern."""
    hours: Hours = {}
    for path in sorted(runs_dir.glob(pattern.format(tau='*', stream='*') + '/results.csv')):
        with path.open() as handle:
            for row in csv.DictReader(handle):
                key = (float(row['tau']), int(float(row['n_runs'])))
                hours.setdefault(key, []).append(float(row['runtime_seconds']) / 3600)
    return hours


def published_hours(spec: dict[str, Any], runs_dir: Path = Path('runs')) -> Hours:
    """Return the wall hours of every published stream of each `(tau, n_runs)` cell."""
    return _cell_hours(spec['published'], runs_dir)


def rerun_hours(spec: dict[str, Any], runs_dir: Path = Path('runs')) -> Hours:
    """Return the wall hours of every stream of each cell already run by the rerun itself (collected)."""
    return _cell_hours(spec['name'], runs_dir)


def rerun_done(spec: dict[str, Any], measured: Hours) -> set[tuple[float, int]]:
    """Return the `(tau, n_runs)` cells finished by every stream of the rerun. They are not resubmitted."""
    return {cell for cell, hours in measured.items() if len(hours) >= spec.get('streams', STREAMS)}


def measured_estimate(
    n_runs: int,
    tau: float,
    measured: Hours,
    stat: Callable[[list[float]], float] = max,
) -> float | None:
    """Estimate a rerun cell's hours from the rerun's own runs, or None if they cannot say."""
    if (tau, n_runs) in measured:
        return stat(measured[(tau, n_runs)])
    estimates = []
    for other in {t for t, _ in measured} - {tau}:
        if (other, n_runs) not in measured:
            continue
        ratios = [
            stat(measured[(tau, n)]) / stat(measured[(other, n)])
            for t, n in measured
            if t == tau and (other, n) in measured
        ]
        if ratios:
            estimates.append(stat(measured[(other, n_runs)]) * max(ratios))
    return max(estimates, default=None)


def rerun_walltime(
    n_runs: int,
    tau: float,
    spec: dict[str, Any],
    published: Hours,
    measured: Hours | None = None,
) -> str:
    """Pick a rerun's wall clock on `shared`, with headroom: the rerun's own times, else the published ones."""
    estimate = measured_estimate(n_runs, tau, measured) if measured else None
    if estimate is not None:
        hours = RERUN_HEADROOM * estimate
    else:
        streams = spec.get('streams', STREAMS)
        recorded = published.get((tau, n_runs), [])
        if published and len(recorded) < streams:
            return SHARED_TIERS[-1][1]
        hours = max(_task_hours(n_runs, tau, spec), RERUN_HEADROOM * max(recorded, default=0.0))
    return next((label for limit, label in SHARED_TIERS if hours <= limit), SHARED_TIERS[-1][1])


def rerun_submit_lines(
    spec: dict[str, Any],
    config_dir: Path,
    published: Hours,
    measured: Hours | None = None,
) -> list[str]:
    """Return the plan and submission commands for a rerun: every stream, one array per tier, on `shared`."""
    cores = spec['cores']
    streams = spec.get('streams', STREAMS)
    done = rerun_done(spec, measured or {})
    lines = [
        '#!/bin/bash',
        'set -euo pipefail',
        '',
        f'for c in {config_dir}/{spec["name"].format(tau="*", stream="*")}.yaml; do',
        '  n=$(basename "$c" .yaml)',
        '  python -m coverchecks.cluster plan --config "$c" --run-dir "runs/$n"',
        'done',
        '',
    ]
    for tau in spec['taus']:
        n_runs_all = ladder(spec, tau)
        tiers: dict[str, list[int]] = {}
        for index, n_runs in enumerate(n_runs_all, start=1):
            if (tau, n_runs) not in done:
                tiers.setdefault(rerun_walltime(n_runs, tau, spec, published, measured), []).append(index)
        for walltime, indices in tiers.items():
            name = spec['name'].format(tau=int(tau * 100), stream='$s')
            lines += [
                f'for s in {" ".join(str(s) for s in range(streams))}; do',
                (
                    f'  sbatch --array={",".join(str(i) for i in indices)} -c {cores} {_memory_option(spec)}'
                    f'-t {walltime} --export=ALL,COVERCHECKS_OSLOM_TIMEOUT={STREAM_TIMEOUT_SECONDS},'
                    f'COVERCHECKS_CONSENSUS_RETAIN=runs/{name}/iterations '
                    f'scripts/slurm/sweep.sbatch "runs/{name}"'
                ),
                'done',
            ]
    return lines


def _print_budget(dataset: str, spec: dict[str, Any], n_configs: int, config_dir: Path) -> None:
    """Print the per-cell cost table and the core-hours of new work, from the cost model."""
    n_runs_all, done, cores = spec['n_runs'], spec['done'], spec['cores']
    streams = spec.get('streams', STREAMS)
    done_streams = min(spec.get('done_streams', STREAMS), streams)
    new_runs = [n for n in n_runs_all if n not in done]
    per_tau = ', '.join(f'{len(ladder(spec, tau))} at tau {tau}' for tau in spec.get('taus', TAUS))
    print(
        f'Wrote {n_configs} configs to {config_dir}/ for dataset {dataset!r} '
        f'({per_tau}, {len(new_runs)} of the longest ladder new)\n',
    )
    print(f'{"tau":>6}{"n_runs":>8}{"core-h/stream":>15}{f"wall on {cores} cores":>20}   status')
    total = 0.0
    for tau in spec.get('taus', TAUS):
        for n_runs in ladder(spec, tau):
            hours = _stream_hours(n_runs, tau, spec)
            pending = streams - (done_streams if n_runs in done else 0)
            total += hours * pending
            print(
                f'{tau:>6}{n_runs:>8}{hours:>15.1f}{_task_hours(n_runs, tau, spec):>18.1f} h'
                f'   {f"NEW on {pending} of {streams} streams" if pending < streams else "NEW"}',
            )
    worst = _task_hours(max(n_runs_all), 0.5, spec)
    print(f'\n  {streams} streams each -> {total:.0f} core-hours of NEW work')
    print(f'  worst single task: {worst:.1f} h wall -> requesting {_walltime(worst)}')
    if dataset == 'enron':
        print('  WARNING: the enron cost model is fitted on cells of at most 64 runs (32 at tau 0.5)')
        print('           and assumes the requested cores scale linearly from the 16 measured. Cells')
        print('           are ordered by n_runs, so a wall-clock kill loses only the largest.')


def _print_rerun_budget(dataset: str, spec: dict[str, Any], n_configs: int, config_dir: Path, measured: Hours) -> None:
    """Print a rerun's cells, done or pending, with the pending ones costed from the rerun's own times."""
    streams, cores = spec.get('streams', STREAMS), spec['cores']
    done = rerun_done(spec, measured)
    per_tau = ', '.join(f'{len(ladder(spec, tau))} at tau {tau}' for tau in spec['taus'])
    print(f'Wrote {n_configs} configs to {config_dir}/ for dataset {dataset!r} ({per_tau})\n')
    print(f'{"tau":>6}{"n_runs":>8}{"wall, slowest":>16}{"core-h, all streams":>22}   status')
    total = 0.0
    for tau in spec['taus']:
        for n_runs in ladder(spec, tau):
            if (tau, n_runs) in done:
                print(
                    f'{tau:>6}{n_runs:>8}{max(measured[(tau, n_runs)]):>14.1f} h{"":>22}   done on all {streams} streams',
                )
                continue
            slowest = measured_estimate(n_runs, tau, measured)
            typical = measured_estimate(n_runs, tau, measured, statistics.fmean)
            if slowest is None or typical is None:
                slowest = typical = _task_hours(n_runs, tau, spec)
                source = 'cost model'
            else:
                source = 'from the rerun'
            total += typical * streams * cores
            print(f'{tau:>6}{n_runs:>8}{slowest:>14.1f} h{typical * streams * cores:>22.0f}   NEW ({source})')
    print(f'\n  {total:.0f} core-hours of NEW work on {cores} cores a task')


def write_configs(spec: dict[str, Any], config_dir: Path, *, undirected: bool = False) -> list[str]:
    """Write one config per (tau, stream) and return their names."""
    streams = spec.get('streams', STREAMS)
    config_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for tau in spec.get('taus', TAUS):
        n_runs_all = ladder(spec, tau)
        for stream in range(streams):
            name = spec['name'].format(tau=int(tau * 100), stream=stream)
            options = spec['dataset_options']
            option_block = ''
            if options:
                rendered = '\n'.join(f'  {k}: {json.dumps(v)}' for k, v in options.items())
                option_block = f'dataset_options:\n{rendered}\n'
            # streams start 1,000 seeds apart, so above 1,000 runs adjacent streams share first-round seeds
            body = f"""method: consensus
dataset: {spec['dataset']}
{option_block}graph_label: {spec['graph_label']}
n_seeds: 1
random_seed_base: {42 + 1000 * stream}
max_tasks: {len(n_runs_all)}
keep_covers: true
stability_metrics: []

grid:
  n_runs: {json.dumps(n_runs_all)}
  tau: [{tau}]
  max_iterations: [{MAX_ITERATIONS}]
  runs: [{BASE_RUNS}]
  weighted: [true]
"""
            if undirected:
                body += '  oslom_undir: [true]\n'
            (config_dir / f'{name}.yaml').write_text(body)
            written.append(name)
    return written


def _caps(values: list[str] | None, parser: argparse.ArgumentParser) -> int | dict[float, int] | None:
    """Read `--max-runs`: one N for every threshold, or TAU:N per threshold."""
    if not values:
        return None
    if len(values) == 1 and ':' not in values[0]:
        return int(values[0])
    if any(':' not in value for value in values):
        parser.error('--max-runs takes one N, or TAU:N for each threshold it caps')
    return {float(tau): int(n) for tau, n in (value.split(':') for value in values)}


def main() -> int:
    """Write one config per (tau, stream) for the chosen dataset and print the budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=sorted(DATASETS), required=True)
    parser.add_argument('--out-dir', type=Path, default=CONFIG_DIR)
    parser.add_argument(
        '--undirected',
        action='store_true',
        help='the rerun with oslom_undir: new run directories, the same design',
    )
    parser.add_argument(
        '--max-runs',
        nargs='+',
        default=None,
        metavar='[TAU:]N',
        help='with --undirected: stop the ladder at N, at every threshold or, as TAU:N, at one (e.g. 0.5:32 0.7:256)',
    )
    parser.add_argument(
        '--tag',
        default=None,
        help='campaign tag for the run-directory names (e.g. c17): a repeat of '
        'completed cells into fresh directories. Requires --undirected',
    )
    parser.add_argument(
        '--taus',
        type=float,
        nargs='+',
        default=None,
        help='with --undirected: the thresholds to run (default both)',
    )
    parser.add_argument(
        '--runs-dir',
        type=Path,
        default=Path('runs'),
        help="with --undirected: the directory holding the published cells' runtimes",
    )
    args = parser.parse_args()
    if (args.max_runs is not None or args.taus or args.tag) and not args.undirected:
        parser.error('--max-runs, --taus, and --tag shape a rerun. Pass --undirected')
    config_dir = args.out_dir
    spec = (
        undirected_spec(args.dataset, _caps(args.max_runs, parser), args.taus, tag=args.tag)
        if args.undirected
        else DATASETS[args.dataset]
    )
    written = write_configs(spec, config_dir, undirected=args.undirected)
    measured = rerun_hours(spec, args.runs_dir) if args.undirected else {}
    if measured:
        _print_rerun_budget(args.dataset, spec, len(written), config_dir, measured)
    else:
        _print_budget(args.dataset, spec, len(written), config_dir)

    if args.undirected:
        published = published_hours(spec, args.runs_dir)
        if not published and not measured:
            print(f'  WARNING: no published runtimes under {args.runs_dir}. Wall clocks come from the cost model alone')
        lines = rerun_submit_lines(spec, config_dir, published, measured)
        script = config_dir / f'SUBMIT_{args.dataset}{UNDIR_TAG}{"_" + args.tag if args.tag else ""}.sh'
    else:
        done, prefix = spec['done'], spec['prefix']
        done_streams = min(spec.get('done_streams', STREAMS), spec.get('streams', STREAMS))
        print()
        if done:
            print(
                f'  Resumes into runs/{prefix}{spec["name"].format(tau="*", stream="*")}. Streams '
                f'0-{done_streams - 1} already hold',
            )
            print(f'  the {"/".join(str(n) for n in sorted(done))} cells, which are not resubmitted.\n')
        lines = submit_lines(spec, config_dir)
        script = config_dir / f'SUBMIT_{args.dataset}.sh'
    script.write_text('\n'.join(lines) + '\n')
    print(f'Plan and submit with `bash {script}`:')
    print('\n'.join(f'  {line}' for line in lines if line and not line.startswith('#')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
