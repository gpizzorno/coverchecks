"""Module implementing the command-line interface for planning, running, and collecting cluster sweeps."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import yaml
from research_helpers.project import ProjectRootNotFoundError, current_project, resolve

from coverchecks.cluster.collect import collect_results, run_status
from coverchecks.cluster.grid import MANIFEST_NAME, Manifest, expand_grid
from coverchecks.cluster.queue import (
    MAX_ARRAY,
    QUARANTINE_SUFFIX,
    build_units,
    by_method,
    expand_run_dirs,
    quarantine,
    read_plan_list,
    read_units,
    shuffled,
    write_queues,
)
from coverchecks.cluster.runner import run_slice, task_index_from_env
from coverchecks.datasets import list_datasets, load_dataset, load_ground_truth
from coverchecks.scoring import DEFAULT_STABILITY_METRICS

# fallback for `contention-factor` under `[tool.research-helpers.sweep]`
CONTENTION_FACTOR = 1.8


def _contention_factor() -> float:
    """Return the configured contention factor, or :data:`CONTENTION_FACTOR` if none is configured."""
    try:
        configured = resolve(current_project().sweep).contention_factor
    except ProjectRootNotFoundError:
        return CONTENTION_FACTOR
    return CONTENTION_FACTOR if configured is None else float(configured)


DEFAULT_TARGET_MINUTES = 30.0


def _load_config(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def plan_config(config_path: Path, run_dir: Path, tasks: int | None = None) -> Manifest:
    """Expand a config's grid, write its manifest into `run_dir`, and return the manifest."""
    config = _load_config(config_path)

    dataset = config['dataset']
    grid = config['grid']
    combos = expand_grid(grid, config.get('graph_label', dataset))

    n_tasks = tasks or min(
        config.get('max_tasks', 1000),
        len(combos),
    )
    n_tasks = max(1, min(n_tasks, len(combos)))

    manifest = Manifest(
        dataset=dataset,
        graph_label=config.get('graph_label', dataset),
        grid=grid,
        combinations=combos,
        n_seeds=config.get('n_seeds', 5),
        random_seed_base=config.get('random_seed_base', 42),
        n_tasks=n_tasks,
        dataset_options=config.get('dataset_options', {}),
        stability_metrics=list(config.get('stability_metrics', DEFAULT_STABILITY_METRICS)),
        keep_covers=bool(config.get('keep_covers', False)),
        method=str(config.get('method', 'slpa')),
    )
    manifest.save(run_dir)
    return manifest


def cmd_plan(args: argparse.Namespace) -> int:
    """Expand the grid, write a manifest, and report the sbatch command to submit."""
    run_dir = Path(args.run_dir)
    manifest = plan_config(Path(args.config), run_dir, args.tasks)
    n_tasks = manifest.n_tasks

    per_task = math.ceil(manifest.n_combinations / n_tasks)
    print(
        f'Planned {manifest.n_combinations} combinations over {n_tasks} array tasks '
        f'(~{per_task} per task), {manifest.n_seeds} seeds each.'
    )
    print(f'Stability metrics: {", ".join(manifest.stability_metrics) or "none (quality only)"}')
    print(f'Keep covers: {"yes -> covers/" if manifest.keep_covers else "no (metrics only)"}')
    print(f'Manifest: {run_dir / MANIFEST_NAME}')
    if n_tasks > 1000:  # noqa: PLR2004
        print(
            'note: no more than ~1000 array elements are recommended; '
            'raise combinations-per-task instead of the task count.'
        )
    print()
    print('Submit with:')
    print(f'  sbatch --array=1-{n_tasks} scripts/slurm/sweep.sbatch {run_dir}')
    return 0


def cmd_plan_list(args: argparse.Namespace) -> int:
    """Plan every (config, run directory) pair of one or more plan lists, in one process."""
    sweeps = combinations = tasks = 0
    for listing in args.list:
        for config, run_dir in read_plan_list(Path(listing)):
            manifest = plan_config(config, run_dir)
            sweeps += 1
            combinations += manifest.n_combinations
            tasks += manifest.n_tasks
    print(f'Planned {sweeps} sweeps: {combinations} combinations in {tasks} slices.')
    print(
        "Queue them with `python -m coverchecks.cluster queue`; one array per sweep would exceed the system's job limits."
    )
    return 0


def cmd_queue(args: argparse.Namespace) -> int:
    """Write queue files of (run directory, slice) units and print the arrays to submit."""
    patterns = list(args.run_dir or [])
    for listing in args.list or []:
        patterns += [str(run_dir) for _, run_dir in read_plan_list(Path(listing))]
    if not patterns:
        print('name the sweeps with --run-dir (paths or quoted globs) or --list', file=sys.stderr)
        return 1
    run_dirs = by_method(
        expand_run_dirs(patterns), set(args.method) if args.method else None, set(args.not_method or [])
    )
    units = build_units(run_dirs, pending=args.pending)
    if args.shuffle is not None:
        units = shuffled(units, args.shuffle)
    if not units:
        print(f'{len(run_dirs)} sweeps, nothing {"pending" if args.pending else "planned"}.')
        return 0
    written = write_queues(units, Path(args.out), args.per_task, args.max_array, force=args.force)
    print(
        f'{len(run_dirs)} sweeps, {len(units)} {"pending " if args.pending else ""}units, '
        f'{args.per_task} per array element, {len(written)} queue file(s).'
    )
    print('\nSubmit with:')
    for path, width in written:
        print(f'  sbatch --array=1-{width} scripts/slurm/queue.sbatch {path} {args.per_task}')
    return 0


def run_unit(  # noqa: PLR0913
    run_dir: Path,
    data_dir: str | Path,
    task_index: int,
    *,
    n_tasks: int | None = None,
    keep_covers: bool = False,
    resume: bool = True,
) -> Path:
    """Run one slice of a sweep, loading its graph from scratch, and return the part file written.

    The graph is never shared between slices, because a detector such as ego-splitting depends on a
    graph's internal order.
    """
    manifest = Manifest.load(run_dir)

    print(f'Loading dataset {manifest.dataset!r} from {data_dir}', flush=True)
    graph = load_dataset(manifest.dataset, data_dir, manifest.dataset_options)
    print(f'Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges', flush=True)

    # loaded wherever it exists
    ground_truth = load_ground_truth(manifest.dataset, data_dir, manifest.dataset_options)
    if ground_truth is None:
        print('Ground truth: none for this dataset; accuracy columns will be absent', flush=True)
    else:
        members = sum(len(v) for v in ground_truth.values())
        print(f'Ground truth: {len(ground_truth)} communities, {members} memberships', flush=True)

    return run_slice(
        run_dir,
        graph,
        task_index=task_index,
        n_tasks=n_tasks or manifest.n_tasks,
        keep_covers=keep_covers or manifest.keep_covers,
        resume=resume,
        ground_truth=ground_truth,
    )


def cmd_run(args: argparse.Namespace) -> int:
    """Run one array task's slice of the sweep."""
    part = run_unit(
        Path(args.run_dir),
        args.data_dir,
        task_index_from_env(args.task),
        n_tasks=args.tasks,
        keep_covers=args.keep_covers,
        resume=not args.no_resume,
    )
    print(f'Wrote {part}')
    return 0


def cmd_run_units(args: argparse.Namespace) -> int:
    """Run one array element's block of a queue file, unit after unit.

    A unit that raises is reported and the rest of the block still runs, and the element then exits
    non-zero.
    """
    element = task_index_from_env(args.element)
    units = read_units(Path(args.units), element, args.per_task)
    print(f'element {element}: {len(units)} unit(s) from {args.units}', flush=True)
    failed = []
    for unit in units:
        print(f'\n=== {unit.run_dir} task {unit.task} ===', flush=True)
        try:
            part = run_unit(Path(unit.run_dir), args.data_dir, unit.task, resume=not args.no_resume)
        except Exception as error:  # noqa: BLE001
            print(
                f'FAILED {unit.run_dir} task {unit.task}: {type(error).__name__}: {error}', file=sys.stderr, flush=True
            )
            failed.append(unit)
            continue
        print(f'Wrote {part}', flush=True)
    if failed:
        print(f'\n{len(failed)} of {len(units)} unit(s) failed:', file=sys.stderr)
        for unit in failed:
            print(f'  {unit.line()}', file=sys.stderr)
        return 1
    return 0


# how often a multi-sweep `collect` reports progress, in sweeps
COLLECT_PROGRESS = 250


def cmd_quarantine(args: argparse.Namespace) -> int:
    """Set aside the results of queue elements that ran twice at once, so `--pending` reruns them."""
    units = [unit for element in args.elements for unit in read_units(Path(args.units), element, args.per_task)]
    counts = quarantine(units, apply=args.apply)
    print(
        f'{len(args.elements)} element(s) of {args.units}: '
        + ', '.join(f'{counts[key]} {key}' for key in ('units', 'part files', 'damaged part files', 'covers'))
    )
    if not args.apply:
        print(f'Nothing changed. With --apply, the part files and covers are renamed *{QUARANTINE_SUFFIX}.')
        return 0
    print(f'Set aside {counts["set aside"]} file(s). Queue what is now missing with `queue --pending`.')
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    """Merge part files into results.csv and results.parquet, for one run directory or many."""
    run_dirs = expand_run_dirs(args.run_dir)
    if len(run_dirs) > 1:
        empty = []
        for number, run_dir in enumerate(run_dirs, start=1):
            try:
                collected = not collect_results(run_dir).empty
            except FileNotFoundError:  # no parts directory, so no slice of this sweep has run
                collected = False
            if not collected:
                empty.append(run_dir)
            if number % COLLECT_PROGRESS == 0:
                print(f'  {number} of {len(run_dirs)} sweeps', flush=True)
        print(f'Collected {len(run_dirs) - len(empty)} of {len(run_dirs)} sweeps.')
        for run_dir in empty:
            print(f'  no results yet: {run_dir}')
        return 1 if empty else 0
    frame = collect_results(run_dirs[0])
    if frame.empty:
        print('No results found.')
        return 1
    print(f'Collected {len(frame)} combinations -> {run_dirs[0] / "results.csv"}')
    print(frame.head(10).to_string(index=False))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Report sweep progress."""
    status = run_status(args.run_dir)
    width = max(len(k) for k in status)
    for key, value in status.items():
        print(f'  {key:<{width}}  {value}')

    unfinished = status.get('unfinished_tasks')
    if unfinished:
        print('\nResubmit the unfinished slices (resume skips what is already done):')
        print(f'  sbatch --array={unfinished} scripts/slurm/sweep.sbatch {args.run_dir}')
        print(
            f'\nNote the array range comes from the MANIFEST '
            f'(n_tasks={status["manifest_n_tasks"]}), not from a config. If `max_tasks` in '
            f'the config\nchanged after this run was planned, the two disagree--re-run '
            f'`plan` to adopt the new value.'
        )
    return 0


def cmd_datasets(_args: argparse.Namespace) -> int:
    """List registered datasets."""
    for name in list_datasets():
        print(f'  {name}')
    print('\n  edgelist:<path>   ad-hoc CSV edge list with source,target columns')
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    """Time a few combinations locally to size the array before submitting."""
    run_dir = Path(args.run_dir)
    manifest = Manifest.load(run_dir)
    graph = load_dataset(manifest.dataset, args.data_dir, manifest.dataset_options)
    # estimate must time the same work the real run does, accuracy scoring included
    ground_truth = load_ground_truth(manifest.dataset, args.data_dir, manifest.dataset_options)

    import random  # noqa: PLC0415
    import time  # noqa: PLC0415

    from coverchecks.cluster.methods import run_parameter_set  # noqa: PLC0415

    # sample at random, not with a stride
    # expand_grid's order makes a strided sample correlated
    rng = random.Random(args.seed)
    sample = rng.sample(manifest.combinations, min(args.samples, manifest.n_combinations))
    timings = []
    for params in sample:
        began = time.time()
        # the same dispatch `run` uses
        run_parameter_set(
            graph,
            params,
            method=manifest.method,
            n_seeds=manifest.n_seeds,
            random_seed_base=manifest.random_seed_base,
            stability_metrics=manifest.stability_metrics,
            ground_truth=ground_truth,
        )
        timings.append(time.time() - began)
        print(f'  {params["combination_id"]}: {timings[-1]:.1f}s', flush=True)

    timings.sort()
    mean = sum(timings) / len(timings)
    total_hours = mean * manifest.n_combinations / 3600
    print(
        f'\nmean {mean:.1f}s/combination over {len(timings)} random samples '
        f'(min {timings[0]:.1f}, median {timings[len(timings) // 2]:.1f}, max {timings[-1]:.1f})'
    )
    if timings[-1] > 3 * timings[0]:
        print(
            'note: wide spread across the grid--treat the mean as approximate and '
            'raise --samples if the array sizing is tight.'
        )

    # scale for contention
    contention = _contention_factor()
    projected = mean * contention
    print(f'projected in-array: ~{projected:.1f}s/combination at {contention}x contention')
    print(
        f'estimated serial total: {total_hours:.1f} core-h alone, '
        f'~{total_hours * contention:.1f} core-h as a full array'
    )

    print('\nper-task wall time, using the in-array projection:')
    for tasks in (100, 500, 1000):
        per_task = math.ceil(manifest.n_combinations / tasks)
        print(f'  {tasks:>4} tasks -> ~{per_task} combos/task -> ~{per_task * projected / 3600:.2f} h wall per task')
    print(
        f'\nPick a task count whose per-task wall time is comfortably under your -t limit,\n'
        f'targeting roughly {DEFAULT_TARGET_MINUTES:.0f} min per task.'
    )
    print(
        f'The {contention}x is from one 120-task array on the shared partition; it '
        f'varies with how\nmany of your tasks share a node. Leave margin on -t regardless.\n'
        f'Change it with contention-factor under [tool.research-helpers.sweep].'
    )
    return 0


def _add_campaign_commands(sub: Any) -> None:
    """Register the campaign commands: plan-list, queue, run-units, and quarantine."""
    plan_list = sub.add_parser('plan-list', help='plan every sweep of one or more plan lists')
    plan_list.add_argument(
        '--list', nargs='+', required=True, help='plan list(s): one "config<TAB>run_dir" per line (PLAN.tsv)'
    )
    plan_list.set_defaults(func=cmd_plan_list)

    queue = sub.add_parser('queue', help="pack sweeps' slices into queue files for few arrays")
    queue.add_argument('--run-dir', nargs='+', default=None, help='planned run directories, or quoted glob patterns')
    queue.add_argument('--list', nargs='+', default=None, help='take the run directories from plan list(s) instead')
    queue.add_argument('--out', required=True, help='queue file stem, e.g. queues/c1_oslom -> queues/c1_oslom.01.units')
    queue.add_argument(
        '--per-task', type=int, required=True, help='units (sweep slices) each array element runs, one after another'
    )
    queue.add_argument(
        '--max-array',
        type=int,
        default=MAX_ARRAY,
        help='elements per array, and so per queue file (default %(default)s)',
    )
    queue.add_argument(
        '--pending', action='store_true', help='only slices with an unfinished combination: resume a queue'
    )
    queue.add_argument(
        '--force', action='store_true', help='rewrite an existing queue of this --out; only once no array reads it'
    )
    queue.add_argument(
        '--method', nargs='+', default=None, help='only sweeps whose manifest names one of these methods, e.g. oslom'
    )
    queue.add_argument(
        '--not-method', nargs='+', default=None, help='leave out sweeps whose manifest names one of these methods'
    )
    queue.add_argument(
        '--shuffle',
        type=int,
        default=None,
        metavar='SEED',
        help='mix the slices of every sweep across elements, in a seeded order, so '
        'element wall times gather around the mean',
    )
    queue.set_defaults(func=cmd_queue)

    run_units = sub.add_parser('run-units', help="run one array element's block of a queue file")
    run_units.add_argument('--units', required=True, help='queue file')
    run_units.add_argument(
        '--per-task', type=int, required=True, help='units per element; must match the value the queue was written with'
    )
    run_units.add_argument('--element', type=int, default=None, help='1-based element (default: $SLURM_ARRAY_TASK_ID)')
    run_units.add_argument('--data-dir', default='data')
    run_units.add_argument('--no-resume', action='store_true', help='recompute combinations already recorded')
    run_units.set_defaults(func=cmd_run_units)

    hold = sub.add_parser('quarantine', help='set aside the results of queue elements that ran twice at once')
    hold.add_argument('--units', required=True, help='queue file the elements ran')
    hold.add_argument(
        '--per-task', type=int, required=True, help='units per element; the value the queue was written with'
    )
    hold.add_argument('--elements', type=int, nargs='+', required=True, help='1-based elements')
    hold.add_argument('--apply', action='store_true', help='rename the files; without it, only report')
    hold.set_defaults(func=cmd_quarantine)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(prog='python -m coverchecks.cluster', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    plan = sub.add_parser('plan', help='expand a grid config into a run manifest')
    plan.add_argument('--config', required=True, help='YAML sweep config')
    plan.add_argument('--run-dir', required=True, help='directory to hold the manifest and results')
    plan.add_argument('--tasks', type=int, default=None, help='number of array tasks')
    plan.set_defaults(func=cmd_plan)

    run = sub.add_parser('run', help="run one array task's slice")
    run.add_argument('--run-dir', required=True)
    run.add_argument('--data-dir', default='data')
    run.add_argument('--task', type=int, default=None, help='1-based index (default: $SLURM_ARRAY_TASK_ID)')
    run.add_argument('--tasks', type=int, default=None, help='override manifest task count')
    run.add_argument('--keep-covers', action='store_true', help='persist per-seed community assignments')
    run.add_argument('--no-resume', action='store_true', help='recompute combinations already recorded')
    run.set_defaults(func=cmd_run)

    _add_campaign_commands(sub)

    collect = sub.add_parser('collect', help='merge part files into results.csv/.parquet')
    collect.add_argument(
        '--run-dir', nargs='+', required=True, help='run directory, or several, or quoted glob patterns'
    )
    collect.set_defaults(func=cmd_collect)

    status = sub.add_parser('status', help='report sweep progress')
    status.add_argument('--run-dir', required=True)
    status.set_defaults(func=cmd_status)

    estimate = sub.add_parser('estimate', help='time sample combinations to size the array')
    estimate.add_argument('--run-dir', required=True)
    estimate.add_argument('--data-dir', default='data')
    estimate.add_argument(
        '--samples', type=int, default=12, help='combinations to time, raise it when per-combination cost varies widely'
    )
    estimate.add_argument('--seed', type=int, default=0, help='RNG seed for sample selection')
    estimate.set_defaults(func=cmd_estimate)

    datasets = sub.add_parser('datasets', help='list registered datasets')
    datasets.set_defaults(func=cmd_datasets)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the command, and return its exit status."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    sys.exit(main())
