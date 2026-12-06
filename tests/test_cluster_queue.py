"""Tests for many sweeps through few arrays (`research_helpers.sweep`'s queues, and `plan-list`, `queue`, `run-units`).

Every slice of every sweep runs exactly once, and a queue regenerated after a partial run reproduces the same slices
rather than dividing them anew.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import pytest
import yaml
from research_helpers import sweep
from research_helpers.sweep import (
    Unit,
    chunk,
    expand_run_dirs,
    read_plan_list,
    read_units,
    shuffled,
    write_queues,
)

from coverchecks.cluster.cli import main
from coverchecks.cluster.grid import PARAM_COLUMNS, Manifest

GRID = {
    'threshold': [0.1, 0.3],
    'max_iterations': [20],
    'min_community_size': [4],
    'max_community_size': [30],
    'target_size_range': [[6, 20]],
    'use_dlpa_weights': [False, True],
}


def collect_results(run_dir: Path, *, write: bool = True) -> pd.DataFrame:
    """Merge a run's part files, like `collect`."""
    return sweep.collect_results(run_dir, write=write, leading=PARAM_COLUMNS, manifest_class=Manifest)


def missing_task_indices(run_dir: Path) -> list[int]:
    """Return the slices with unfinished combinations, read through this project's manifest."""
    return sweep.missing_task_indices(run_dir, manifest_class=Manifest)


def build_units(run_dirs: list[Path], *, pending: bool = False) -> list[Unit]:
    """Return the sweeps' slices, read through this project's manifest."""
    return sweep.build_units(run_dirs, pending=pending, manifest_class=Manifest)


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    """Two SLPA sweeps (four combinations over two slices each) and their plan list."""
    graph = nx.DiGraph()
    for block in range(3):
        base = block * 12
        graph.add_edges_from((base + i, base + j) for i in range(12) for j in range(12)
                             if i != j and (i + j) % 3 == 0)
    graph.add_edges_from([(1, 13), (13, 25)])
    edges = tmp_path / 'toy.csv'
    edges.write_text('source,target\n' + ''.join(f'{u},{v}\n' for u, v in graph.edges()))

    lines = []
    for name in ('alpha', 'beta'):
        config = tmp_path / f'{name}.yaml'
        config.write_text(yaml.safe_dump({
            'dataset': f'edgelist:{edges}', 'graph_label': name, 'n_seeds': 2,
            'max_tasks': 2, 'stability_metrics': ['omega'], 'grid': GRID}))
        lines.append(f'{config}\t{tmp_path / "runs" / name}')
    (tmp_path / 'PLAN.tsv').write_text('# generated\n\n' + '\n'.join(lines) + '\n')
    return tmp_path


def test_a_plan_list_is_read_and_a_malformed_line_is_refused(tmp_path: Path) -> None:
    good = tmp_path / 'good.tsv'
    good.write_text('# comment\n\na.yaml\truns/a\n')
    assert read_plan_list(good) == [(Path('a.yaml'), Path('runs/a'))]

    bad = tmp_path / 'bad.tsv'
    bad.write_text('a.yaml runs/a\n')
    with pytest.raises(ValueError, match=r'bad\.tsv:1'):
        read_plan_list(bad)


def test_plan_list_plans_every_sweep(campaign: Path) -> None:
    assert main(['plan-list', '--list', str(campaign / 'PLAN.tsv')]) == 0
    for name in ('alpha', 'beta'):
        assert (campaign / 'runs' / name / 'manifest.json').exists()


def test_run_dirs_expand_from_globs_and_refuse_unplanned_paths(campaign: Path) -> None:
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    runs = campaign / 'runs'

    assert expand_run_dirs([str(runs / '*')]) == [runs / 'alpha', runs / 'beta']
    assert expand_run_dirs([str(runs / 'alpha'), str(runs / 'a*')]) == [runs / 'alpha']
    with pytest.raises(FileNotFoundError, match='no manifest'):
        expand_run_dirs([str(campaign)])
    with pytest.raises(FileNotFoundError, match='matches no planned'):
        expand_run_dirs([str(runs / 'z*')])


def test_every_slice_is_one_unit_and_chunks_respect_the_array_width() -> None:
    units = [Unit('r', t) for t in range(1, 26)]
    parts = chunk(units, per_task=3, max_array=4)

    assert [len(p) for p in parts] == [12, 12, 1]
    assert [u for p in parts for u in p] == units
    with pytest.raises(ValueError, match='at least 1'):
        chunk(units, per_task=0, max_array=4)


def test_an_element_reads_exactly_its_block(tmp_path: Path) -> None:
    units = [Unit(f'runs/s{t % 3}', t) for t in range(1, 8)]
    [(path, width)] = write_queues(units, tmp_path / 'q', per_task=3)

    assert width == 3
    blocks = [read_units(path, element, 3) for element in (1, 2, 3)]
    assert [u for block in blocks for u in block] == units
    assert read_units(path, 4, 3) == []


def test_a_live_queue_is_not_overwritten_and_a_forced_rewrite_prunes_it(tmp_path: Path) -> None:
    """Pending elements read their block when they start, so rewriting their file would misroute them."""
    units = [Unit('r', t) for t in range(1, 10)]
    write_queues(units, tmp_path / 'q', per_task=1, max_array=3)
    assert len(list(tmp_path.glob('q.*.units'))) == 3

    with pytest.raises(FileExistsError, match='new stem'):
        write_queues(units[:2], tmp_path / 'q', per_task=1, max_array=3)
    write_queues(units[:2], tmp_path / 'q', per_task=1, max_array=3, force=True)
    assert [p.name for p in tmp_path.glob('q.*.units')] == ['q.01.units']


def test_the_queue_runs_every_slice_once_and_pending_finds_what_is_left(
    campaign: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    out = campaign / 'queues' / 'toy'
    assert main(['queue', '--list', str(campaign / 'PLAN.tsv'), '--out', str(out),
                 '--per-task', '3']) == 0
    assert 'sbatch --array=1-2 <your queue script>' in capsys.readouterr().out
    queue = campaign / 'queues' / 'toy.01.units'

    # element 1 runs three of the four slices, and the fourth is left for a resumed queue
    assert main(['run-units', '--units', str(queue), '--per-task', '3', '--element', '1']) == 0
    runs = [campaign / 'runs' / 'alpha', campaign / 'runs' / 'beta']
    assert missing_task_indices(runs[0]) == []
    assert missing_task_indices(runs[1]) == [2]
    assert build_units(runs, pending=True) == [Unit(str(runs[1]), 2)]

    main(['queue', '--run-dir', str(campaign / 'runs' / '*'), '--out', f'{out}_r1',
          '--per-task', '3', '--pending'])
    resumed = campaign / 'queues' / 'toy_r1.01.units'
    assert resumed.read_text() == f'{runs[1]}\t2\n'
    assert main(['run-units', '--units', str(resumed), '--per-task', '3', '--element', '1']) == 0

    assert main(['collect', '--run-dir', str(campaign / 'runs' / '*')]) == 0
    for run_dir in runs:
        frame = collect_results(run_dir, write=False)
        assert len(frame) == 4
        assert frame['combination_id'].is_unique


@pytest.mark.xfail(
    strict=True,
    raises=FileNotFoundError,
    reason="research_helpers.sweep's collect over several sweeps stops at one with no parts directory",
)
def test_collecting_many_sweeps_lists_one_that_never_ran(
    campaign: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """An element killed early leaves later sweeps with no parts directory, and `collect` names them."""
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    runs = campaign / 'runs'
    queue = campaign / 'alpha.units'
    queue.write_text(f'{runs / "alpha"}\t1\n{runs / "alpha"}\t2\n')
    assert main(['run-units', '--units', str(queue), '--per-task', '2', '--element', '1']) == 0
    capsys.readouterr()

    assert main(['collect', '--run-dir', str(runs / '*')]) == 1
    out = capsys.readouterr().out
    assert 'collected 1 of 2 sweeps' in out
    assert f'no results yet: {runs / "beta"}' in out
    with pytest.raises(FileNotFoundError, match='parts'):
        collect_results(runs / 'beta')


def test_a_failing_unit_does_not_stop_its_block(
    campaign: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    runs = campaign / 'runs'
    queue = campaign / 'mixed.units'
    queue.write_text(f'{runs / "missing"}\t1\n{runs / "alpha"}\t1\n')

    assert main(['run-units', '--units', str(queue), '--per-task', '2', '--element', '1']) == 1
    assert 'FAILED' in capsys.readouterr().err
    assert missing_task_indices(runs / 'alpha') == [2]


def test_the_queue_script_sets_up_the_job_exactly_as_the_sweep_script_does() -> None:
    """The two scripts share one environment block (module, activation, interpreter checks, and thread caps)."""
    slurm = Path(__file__).parent.parent / 'scripts' / 'slurm'

    def block(name: str) -> str:
        text = (slurm / name).read_text()
        return text[text.index('mkdir -p logs'):text.index('echo "python=$PYTHON"')]

    assert block('queue.sbatch') == block('sweep.sbatch')
    assert 'run-units' in (slurm / 'queue.sbatch').read_text()


def test_estimate_times_the_sweeps_own_method(campaign: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`estimate` times the method the manifest names, through the dispatch that `run` uses."""
    edges = campaign / 'toy.csv'
    config = campaign / 'leiden.yaml'
    config.write_text(yaml.safe_dump({
        'method': 'leiden', 'dataset': f'edgelist:{edges}', 'graph_label': 'toy', 'n_seeds': 2,
        'stability_metrics': ['omega'], 'grid': {'resolution': [0.5, 1.0]}}))
    run_dir = campaign / 'runs' / 'leiden'
    assert main(['plan', '--config', str(config), '--run-dir', str(run_dir)]) == 0

    assert main(['estimate', '--run-dir', str(run_dir), '--samples', '2']) == 0
    assert 's/combination over 2 random samples' in capsys.readouterr().out


def test_a_shuffled_queue_is_the_same_units_in_a_seeded_order() -> None:
    units = [Unit(f'runs/s{t // 10}', t % 10 + 1) for t in range(100)]
    mixed = shuffled(units, 7)

    assert mixed != units
    assert sorted(mixed, key=Unit.line) == sorted(units, key=Unit.line)
    assert shuffled(units, 7) == mixed, 'a regenerated queue must be the same queue'
    first_block = {u.run_dir for u in mixed[:10]}
    assert len(first_block) > 1, 'an element should draw from more than one sweep'


def test_a_campaign_is_split_by_the_method_its_manifests_name(campaign: Path) -> None:
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    edges = campaign / 'toy.csv'
    config = campaign / 'leiden.yaml'
    config.write_text(yaml.safe_dump({
        'method': 'leiden', 'dataset': f'edgelist:{edges}', 'graph_label': 'toy', 'n_seeds': 2,
        'grid': {'resolution': [0.5, 1.0]}}))
    main(['plan', '--config', str(config), '--run-dir', str(campaign / 'runs' / 'gamma')])
    pattern = str(campaign / 'runs' / '*')

    main(['queue', '--run-dir', pattern, '--method', 'leiden', '--out', str(campaign / 'q' / 'l'),
          '--per-task', '5'])
    main(['queue', '--run-dir', pattern, '--not-method', 'leiden',
          '--out', str(campaign / 'q' / 'o'), '--per-task', '5'])

    leiden = (campaign / 'q' / 'l.01.units').read_text().splitlines()
    others = (campaign / 'q' / 'o.01.units').read_text().splitlines()
    assert {line.split('\t')[0] for line in leiden} == {str(campaign / 'runs' / 'gamma')}
    assert {line.split('\t')[0] for line in others} == {
        str(campaign / 'runs' / 'alpha'), str(campaign / 'runs' / 'beta')}


# ---------------------------------------------------------------------------
# elements that ran twice at once
# ---------------------------------------------------------------------------


def _ran(campaign: Path, *, covers: bool = False) -> tuple[Path, list[Path]]:
    """Plan and run the whole toy campaign through a queue of two elements."""
    if covers:
        for name in ('alpha', 'beta'):
            config = campaign / f'{name}.yaml'
            config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()), 'keep_covers': True}))
    main(['plan-list', '--list', str(campaign / 'PLAN.tsv')])
    main(['queue', '--list', str(campaign / 'PLAN.tsv'), '--out', str(campaign / 'queues' / 'toy'),
          '--per-task', '3'])
    queue = campaign / 'queues' / 'toy.01.units'
    for element in (1, 2):
        assert main(['run-units', '--units', str(queue), '--per-task', '3', '--element', str(element)]) == 0
    return queue, [campaign / 'runs' / 'alpha', campaign / 'runs' / 'beta']


def test_a_nul_tail_swallows_the_line_a_resumed_task_appends(campaign: Path) -> None:
    """A line appended after a NUL tail is lost, so a unit run twice at once is set aside rather than resumed."""
    queue, runs = _ran(campaign)
    part = runs[1] / 'parts' / 'task-00002.jsonl'
    part.write_bytes(b'\x00' * 40)  # what two nodes appending to one file left behind

    assert missing_task_indices(runs[1]) == [2]
    assert main(['run', '--run-dir', str(runs[1]), '--task', '2']) == 0
    assert missing_task_indices(runs[1]) == [2], 'the rerun wrote its line onto the NULs'

    assert main(['quarantine', '--units', str(queue), '--per-task', '3', '--elements', '2', '--apply']) == 0
    assert main(['run', '--run-dir', str(runs[1]), '--task', '2']) == 0
    assert missing_task_indices(runs[1]) == []


def test_quarantine_sets_aside_an_elements_parts_and_covers_and_pending_reruns_them(
    campaign: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    queue, runs = _ran(campaign, covers=True)
    damaged = runs[0] / 'parts' / 'task-00001.jsonl'
    damaged.write_bytes(damaged.read_bytes() + b'\x00' * 40)
    before = {p: p.read_bytes() for p in campaign.rglob('*') if p.is_file()}
    capsys.readouterr()

    assert main(['quarantine', '--units', str(queue), '--per-task', '3', '--elements', '1']) == 0
    report = capsys.readouterr().out
    assert '3 units, 3 part files, 1 damaged part files, 6 artefacts' in report
    assert {p: p.read_bytes() for p in campaign.rglob('*') if p.is_file()} == before, 'a dry run changes nothing'

    assert main(['quarantine', '--units', str(queue), '--per-task', '3', '--elements', '1', '--apply']) == 0
    assert 'set aside 9 file(s)' in capsys.readouterr().out
    assert sorted(p.name for p in (runs[0] / 'parts').iterdir()) == [
        'task-00001.jsonl.quarantined', 'task-00002.jsonl.quarantined']
    assert build_units(runs, pending=True) == [Unit(str(runs[0]), 1), Unit(str(runs[0]), 2),
                                                Unit(str(runs[1]), 1)]

    main(['queue', '--run-dir', str(campaign / 'runs' / '*'), '--out', str(campaign / 'queues' / 'toy_r1'),
          '--per-task', '3', '--pending'])
    assert main(['run-units', '--units', str(campaign / 'queues' / 'toy_r1.01.units'),
                 '--per-task', '3', '--element', '1']) == 0
    capsys.readouterr()
    assert main(['collect', '--run-dir', str(campaign / 'runs' / '*')]) == 0
    assert 'malformed' not in capsys.readouterr().out
    for run_dir in runs:
        assert len(collect_results(run_dir, write=False)) == 4
        assert len(list((run_dir / 'covers').glob('*.json'))) == 4
