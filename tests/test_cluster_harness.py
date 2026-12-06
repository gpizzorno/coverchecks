"""Tests of the Slurm sweep harness: each combination runs once across the array, and a killed task resumes."""

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest
from research_helpers import sweep
from research_helpers.sweep import array_spec, completed_ids

from coverchecks.cluster.cli import SliceContext, evaluate
from coverchecks.cluster.grid import (
    COVERS_DIR,
    COVERS_KEY,
    PARAM_COLUMNS,
    Manifest,
    combination_id,
    expand_grid,
    slice_bounds,
)
from coverchecks.scoring import score_parameter_set

GRID = {
    'threshold': [0.1, 0.3],
    'max_iterations': [20],
    'min_community_size': [4],
    'max_community_size': [30],
    'target_size_range': [[6, 20]],
    'use_dlpa_weights': [False, True],
}


@pytest.fixture
def graph() -> nx.DiGraph:
    """Build three dense blocks of 12 nodes, joined by two arcs."""
    g = nx.DiGraph()
    for block in range(3):
        base = block * 12
        for i in range(12):
            for j in range(12):
                if i != j and (i + j) % 3 == 0:
                    g.add_edge(base + i, base + j)
    g.add_edge(1, 13)
    g.add_edge(13, 25)
    return g


def run_slice(
    run_dir: Path,
    graph: nx.DiGraph,
    task_index: int,
    n_tasks: int | None = None,
    *,
    keep_covers: bool = False,
    resume: bool = True,
) -> Path:
    """Run one slice on an in-memory graph, like `python -m coverchecks.cluster run` on a loaded one."""
    manifest = Manifest.load(run_dir)
    keep = keep_covers or manifest.keep_covers
    return sweep.run_slice(
        run_dir,
        evaluate,
        task_index=task_index,
        n_tasks=n_tasks,
        context=SliceContext(manifest, graph, None, keep_covers=keep),
        resume=resume,
        artefact_key=COVERS_KEY if keep else None,
        artefacts_dir=COVERS_DIR,
        manifest_class=Manifest,
    )


def collect_results(run_dir: Path, *, write: bool = True) -> pd.DataFrame:
    """Merge a run's part files, like `python -m coverchecks.cluster collect`."""
    return sweep.collect_results(run_dir, write=write, leading=PARAM_COLUMNS, manifest_class=Manifest)


def missing_task_indices(run_dir: Path) -> list[int]:
    """Return the slices with unfinished combinations, read through this project's manifest."""
    return sweep.missing_task_indices(run_dir, manifest_class=Manifest)


def run_status(run_dir: Path) -> dict:
    """Report a run's progress, read through this project's manifest."""
    return sweep.run_status(run_dir, manifest_class=Manifest)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """Return a planned run directory with four combinations over two tasks."""
    combos = expand_grid(GRID, 'toy')
    Manifest(
        dataset='toy',
        graph_label='toy',
        grid=GRID,
        combinations=combos,
        n_seeds=2,
        n_tasks=2,
    ).save(tmp_path)
    return tmp_path


# ---------------------------------------------------------------------------
# grid expansion
# ---------------------------------------------------------------------------


def test_expand_grid_is_the_full_cartesian_product() -> None:
    combos = expand_grid(GRID, 'toy')
    assert len(combos) == 2 * 1 * 1 * 1 * 1 * 2
    assert all(c['graph_label'] == 'toy' for c in combos)


def test_expand_grid_converts_target_range_to_tuple() -> None:
    """YAML gives a list, but slpa() takes the range as a tuple, which a JSON round-trip preserves."""
    combos = expand_grid({'target_size_range': [[6, 20]]}, 'toy')
    assert combos[0]['target_size_range'] == (6, 20)


def test_expand_grid_rejects_empty() -> None:
    with pytest.raises(ValueError, match='empty'):
        expand_grid({}, 'toy')


def test_combination_id_is_order_independent() -> None:
    """The ID must depend on values, not on dict insertion order, or resume breaks."""
    forward = {'a': 1, 'b': 2, 'graph_label': 'x'}
    backward = {'graph_label': 'x', 'b': 2, 'a': 1}
    assert combination_id(forward) == combination_id(backward)


def test_combination_id_distinguishes_values() -> None:
    assert combination_id({'threshold': 0.1}) != combination_id({'threshold': 0.2})


# ---------------------------------------------------------------------------
# slicing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('n_items', [1, 2, 7, 100, 2160])
@pytest.mark.parametrize('n_tasks', [1, 3, 8, 500])
def test_slices_cover_every_item_exactly_once(n_items: int, n_tasks: int) -> None:
    tasks = min(n_tasks, n_items)
    covered: list[int] = []
    for task in range(1, tasks + 1):
        start, end = slice_bounds(n_items, tasks, task)
        covered.extend(range(start, end))
    assert sorted(covered) == list(range(n_items)), 'array coverage is not a partition'


def test_slices_are_balanced() -> None:
    """Uneven divisions must differ by at most one item, or wall times skew."""
    sizes = [end - start for t in range(1, 8) for start, end in [slice_bounds(100, 7, t)]]
    assert max(sizes) - min(sizes) <= 1


def test_slice_bounds_rejects_out_of_range_task() -> None:
    with pytest.raises(ValueError, match='outside'):
        slice_bounds(10, 3, 4)


# ---------------------------------------------------------------------------
# Manifest round-trip
# ---------------------------------------------------------------------------


def test_manifest_round_trips(run_dir: Path) -> None:
    loaded = Manifest.load(run_dir)
    assert loaded.n_combinations == 4
    assert loaded.n_seeds == 2
    # tuple-ness must survive JSON, which has no tuple type
    assert loaded.combinations[0]['target_size_range'] == (6, 20)


def test_manifest_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='plan'):
        Manifest.load(tmp_path)


# ---------------------------------------------------------------------------
# running and collecting
# ---------------------------------------------------------------------------


def test_full_array_produces_one_row_per_combination(run_dir: Path, graph: nx.DiGraph) -> None:
    for task in (1, 2):
        run_slice(run_dir, graph, task_index=task)

    frame = collect_results(run_dir)
    assert len(frame) == 4
    assert frame['combination_id'].nunique() == 4
    assert set(frame['use_dlpa_weights']) == {True, False}
    # the quality measures and stability indices survive serialization
    for column in ('ov_modularity_mean', 'dq_modularity_mean', 'omega_mean', 'onmi_mean'):
        assert column in frame.columns
        assert frame[column].notna().all()


def test_parameters_are_recoverable_from_results(run_dir: Path, graph: nx.DiGraph) -> None:
    """The swept parameters must round-trip, not be overwritten by detected statistics."""
    run_slice(run_dir, graph, task_index=1)
    frame = collect_results(run_dir)
    assert set(frame['min_community_size']) == {4}
    assert set(frame['max_community_size']) == {30}
    assert 'detected_min_size' in frame.columns


def test_resume_skips_completed_combinations(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1)
    first = len(collect_results(run_dir, write=False))

    run_slice(run_dir, graph, task_index=1)  # a requeued task re-runs the same slice
    assert len(collect_results(run_dir, write=False)) == first, 'resume duplicated work'


def test_no_resume_recomputes_but_collect_deduplicates(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1)
    run_slice(run_dir, graph, task_index=1, resume=False)

    raw = (run_dir / 'parts' / 'task-00001.jsonl').read_text().strip().split('\n')
    assert len(raw) == 4, 'expected duplicate records on disk'  # two combinations, each run twice
    assert len(collect_results(run_dir, write=False)) == 2, 'collect failed to de-duplicate'


@pytest.mark.xfail(
    strict=True,
    reason="research_helpers.sweep.run_slice reports '0 to run' but no warning for a slice resumed into nothing",
)
def test_a_resumed_no_op_says_so_loudly(
    run_dir: Path, graph: nx.DiGraph, capsys: pytest.CaptureFixture[str],
) -> None:
    """A task that resumes into nothing must not look like a successful run.

    `combination_id` hashes parameter values alone, so after an environment change every combination is still
    "already done", nothing is recomputed, and `collect` aggregates the stale rows.
    """
    run_slice(run_dir, graph, task_index=1)
    capsys.readouterr()

    run_slice(run_dir, graph, task_index=1)
    out = capsys.readouterr().out
    assert '0 to run' in out
    assert 'nothing to do' in out
    assert 'COVERCHECKS_NO_RESUME' in out, 'the warning must name the way out'


def test_no_op_warning_is_absent_when_work_was_done(
    run_dir: Path, graph: nx.DiGraph, capsys: pytest.CaptureFixture[str],
) -> None:
    run_slice(run_dir, graph, task_index=1)
    assert 'nothing to do' not in capsys.readouterr().out


def test_no_op_warning_is_absent_under_no_resume(
    run_dir: Path, graph: nx.DiGraph, capsys: pytest.CaptureFixture[str],
) -> None:
    run_slice(run_dir, graph, task_index=1)
    capsys.readouterr()

    run_slice(run_dir, graph, task_index=1, resume=False)
    assert 'nothing to do' not in capsys.readouterr().out


def test_covers_are_dropped_by_default(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1)
    record = json.loads((run_dir / 'parts' / 'task-00001.jsonl').read_text().split('\n')[0])
    assert 'communities_list' not in record


def test_keep_covers_writes_them_separately(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1, keep_covers=True)
    covers = list((run_dir / 'covers').glob('*.json'))
    assert covers
    payload = json.loads(covers[0].read_text())
    assert len(payload) == 2, 'expected one cover per seed'


def test_partial_line_from_a_killed_task_is_tolerated(run_dir: Path, graph: nx.DiGraph) -> None:
    """A task killed mid-write leaves a truncated JSON line, which `collect` skips and never counts as done."""
    run_slice(run_dir, graph, task_index=1)
    part = run_dir / 'parts' / 'task-00001.jsonl'
    with part.open('a') as handle:
        handle.write('{"combination_id": "truncated", "ov_mod')

    assert len(collect_results(run_dir, write=False)) == 2
    assert 'truncated' not in completed_ids(run_dir)


def test_status_reports_progress(run_dir: Path, graph: nx.DiGraph) -> None:
    assert run_status(run_dir)['completed'] == 0

    run_slice(run_dir, graph, task_index=1)
    status = run_status(run_dir)
    assert status['planned'] == 4
    assert status['completed'] == 2
    assert status['remaining'] == 2
    assert status['percent'] == 50.0


def test_collect_writes_csv(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1)
    collect_results(run_dir)
    assert (run_dir / 'results.csv').exists()


def test_collect_without_parts_raises(run_dir: Path) -> None:
    with pytest.raises(FileNotFoundError, match='parts'):
        collect_results(run_dir)


# ---------------------------------------------------------------------------
# selective stability indices
#
# a skipped index is absent from the results, not 0.0, so that it cannot be read as a measurement
# ---------------------------------------------------------------------------

STABILITY_KEYS = ('omega_mean', 'omega_min', 'onmi_mean', 'onmi_min', 'ari_mean', 'ari_min')


def _planned(tmp_path: Path, stability_metrics: list[str]) -> Path:
    Manifest(
        dataset='toy',
        graph_label='toy',
        grid=GRID,
        combinations=expand_grid(GRID, 'toy'),
        n_seeds=2,
        n_tasks=1,
        stability_metrics=stability_metrics,
    ).save(tmp_path)
    return tmp_path


def test_manifest_defaults_to_all_stability_metrics(run_dir: Path) -> None:
    assert Manifest.load(run_dir).stability_metrics == ['omega', 'onmi', 'ari']


def test_manifest_without_the_field_still_loads(run_dir: Path) -> None:
    """A manifest without `stability_metrics` loads with every index."""
    path = run_dir / 'manifest.json'
    data = json.loads(path.read_text())
    del data['stability_metrics']
    path.write_text(json.dumps(data))

    assert Manifest.load(run_dir).stability_metrics == ['omega', 'onmi', 'ari']


def test_skipping_stability_omits_the_columns(tmp_path: Path, graph: nx.DiGraph) -> None:
    run_slice(_planned(tmp_path, []), graph, task_index=1)
    frame = collect_results(tmp_path)

    for key in STABILITY_KEYS:
        assert key not in frame.columns, f'{key} present despite being skipped'
    # the quality measures are untouched
    for key in ('ov_modularity_mean', 'dq_modularity_mean', 'lq_modularity_mean'):
        assert key in frame.columns


def test_selecting_one_stability_metric_excludes_the_others(tmp_path: Path, graph: nx.DiGraph) -> None:
    run_slice(_planned(tmp_path, ['omega']), graph, task_index=1)
    frame = collect_results(tmp_path)

    assert 'omega_mean' in frame.columns
    assert 'omega_min' in frame.columns
    for key in ('onmi_mean', 'onmi_min', 'ari_mean', 'ari_min'):
        assert key not in frame.columns


def test_all_stability_metrics_are_present_by_default(run_dir: Path, graph: nx.DiGraph) -> None:
    run_slice(run_dir, graph, task_index=1, n_tasks=1)
    frame = collect_results(run_dir)

    for key in STABILITY_KEYS:
        assert key in frame.columns


def test_unknown_stability_metric_is_rejected(graph: nx.DiGraph) -> None:
    params = {'graph_label': 'toy', 'threshold': 0.3, 'max_iterations': 5}
    with pytest.raises(ValueError, match='unknown stability metrics'):
        score_parameter_set(graph, params, n_seeds=2, stability_metrics=['omega', 'bogus'])


# ---------------------------------------------------------------------------
# a narrower array than the manifest plans
#
# slices come from the manifest, not SLURM_ARRAY_TASK_COUNT, so a narrower array leaves the tail unrun, silently
# ---------------------------------------------------------------------------


def test_status_names_the_unfinished_task_indices(run_dir: Path, graph: nx.DiGraph) -> None:
    """A two-task manifest with only task 1 run points at task 2."""
    run_slice(run_dir, graph, task_index=1, n_tasks=2)

    status = run_status(run_dir)
    assert status['remaining'] > 0
    assert status['manifest_n_tasks'] == 2
    assert status['unfinished_tasks'] == '2'


def test_status_omits_the_hint_when_complete(run_dir: Path, graph: nx.DiGraph) -> None:
    """A finished run carries no resubmission hint."""
    for task in (1, 2):
        run_slice(run_dir, graph, task_index=task, n_tasks=2)

    status = run_status(run_dir)
    assert status['remaining'] == 0
    assert 'unfinished_tasks' not in status
    assert 'manifest_n_tasks' not in status


def test_missing_indices_are_empty_for_a_finished_run(run_dir: Path, graph: nx.DiGraph) -> None:
    for task in (1, 2):
        run_slice(run_dir, graph, task_index=task, n_tasks=2)
    assert missing_task_indices(run_dir) == []


def test_missing_indices_cover_every_unrun_task(tmp_path: Path, graph: nx.DiGraph) -> None:
    """A grid of 24 combinations over 12 tasks, of which only tasks 1 to 8 run."""
    grid = {
        'threshold': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        'max_iterations': [20, 30],
        'min_community_size': [4],
        'max_community_size': [30],
        'target_size_range': [[6, 20]],
        'use_dlpa_weights': [False, True],
    }
    combos = expand_grid(grid, 'toy')
    assert len(combos) == 24
    Manifest(dataset='toy', graph_label='toy', grid=grid, combinations=combos,
             n_seeds=1, n_tasks=12, stability_metrics=[]).save(tmp_path)

    for task in range(1, 9):
        run_slice(tmp_path, graph, task_index=task)

    status = run_status(tmp_path)
    assert status['completed'] == 16
    assert status['remaining'] == 8
    assert missing_task_indices(tmp_path) == [9, 10, 11, 12]
    assert status['unfinished_tasks'] == '9-12'


@pytest.mark.parametrize(
    ('indices', 'expected'),
    [
        ([], ''),
        ([3], '3'),
        ([9, 10, 11, 12], '9-12'),
        ([1, 3, 4, 5, 9], '1,3-5,9'),
        ([2, 4, 6], '2,4,6'),
    ],
)
def test_index_ranges_condense_to_sbatch_syntax(indices: list[int], expected: str) -> None:
    """The hint is valid `sbatch --array=` syntax.

    The rendering lives in `research_helpers.sweep`, so these cases pin its contract.
    """
    assert array_spec(indices) == expected


def test_the_combination_id_is_the_one_the_readme_pins() -> None:
    """The id is the contract with every run directory already on disk.

    The README gives this value as the check that `research-helpers` resolved to a version with the same identity
    function.
    """
    assert combination_id({'a': 1}) == 'e4ad4daad53a'

