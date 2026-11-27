"""Module supporting the execution of a single job-array task."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import networkx as nx
from research_helpers.sweep import PARTS_DIR, completed_ids, jsonable, task_index_from_env

from coverchecks.cluster.grid import Manifest, slice_bounds
from coverchecks.cluster.methods import run_parameter_set

__all__ = ['COVERS_DIR', 'PARTS_DIR', 'completed_ids', 'run_slice', 'task_index_from_env']

# not research-helpers' `artifacts/`
COVERS_DIR = 'covers'


def run_slice(  # noqa: PLR0913
    run_dir: str | Path,
    graph: nx.Graph | nx.DiGraph,
    task_index: int,
    n_tasks: int | None = None,
    keep_covers: bool = False,  # noqa: FBT001
    resume: bool = True,  # noqa: FBT001
    ground_truth: dict[int, list[Any]] | None = None,
) -> Path:
    """Run this task's slice of the sweep and append results to its own part file.

    Each task writes only to its own ``parts/task-<index>.jsonl``.

    Arguments:
        run_dir: Run directory containing the manifest
        graph: The graph to run against
        task_index: 1-based SLURM_ARRAY_TASK_ID
        n_tasks: Total array tasks (default the manifest's value)
        keep_covers: Also persist per-seed community assignments to ``covers/``
        resume: Skip combinations already present in the run's parts
        ground_truth: Reference cover for accuracy scoring, or None when the dataset has none

    Returns:
        Path to this task's part file

    """
    run_dir = Path(run_dir)
    manifest = Manifest.load(run_dir)
    n_tasks = n_tasks or manifest.n_tasks

    start, end = slice_bounds(manifest.n_combinations, n_tasks, task_index)
    assigned = manifest.combinations[start:end]

    parts_dir = run_dir / PARTS_DIR
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_path = parts_dir / f'task-{task_index:05d}.jsonl'

    already = completed_ids(run_dir) if resume else set()
    todo = [c for c in assigned if c['combination_id'] not in already]

    print(
        f'[task {task_index}/{n_tasks}] combinations {start}..{end - 1} '
        f'({len(assigned)} assigned, {len(assigned) - len(todo)} already done, {len(todo)} to run)',
        flush=True,
    )

    if assigned and not todo and resume:
        print(
            f'[task {task_index}/{n_tasks}] nothing to do: every combination in this slice '
            'already has a row in parts/. If you are re-running because the CODE or the '
            'ENVIRONMENT changed, this task has just done nothing--resubmit with '
            'COVERCHECKS_NO_RESUME=1 (or pass --no-resume).',
            flush=True,
        )

    if keep_covers:
        (run_dir / COVERS_DIR).mkdir(parents=True, exist_ok=True)

    with part_path.open('a') as handle:
        for i, params in enumerate(todo, start=1):
            began = time.time()
            result = run_parameter_set(
                graph,
                params,
                method=manifest.method,
                n_seeds=manifest.n_seeds,
                random_seed_base=manifest.random_seed_base,
                stability_metrics=manifest.stability_metrics,
                ground_truth=ground_truth,
            )

            covers = result.pop('communities_list', None)
            if keep_covers and covers is not None:
                cover_path = run_dir / COVERS_DIR / f'{params["combination_id"]}.json'
                with cover_path.open('w') as cover_handle:
                    json.dump(jsonable(covers), cover_handle)

            result['combination_id'] = params['combination_id']
            result['task_index'] = task_index
            result['runtime_seconds'] = round(time.time() - began, 3)

            handle.write(json.dumps(jsonable(result)) + '\n')
            handle.flush()  # survive a mid-array kill on requeue partitions

            print(
                f'[task {task_index}] {i}/{len(todo)} {params["combination_id"]} in {result["runtime_seconds"]:.1f}s',
                flush=True,
            )

    return part_path
