"""Tests for the configuration of the consensus runs.

Completed settings are recognized by a hash of their parameter values, so the existing streams keep their
names and the per-call time limit stays out of the grid.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from coverchecks.cluster.methods import DEFAULT_STREAM_TIMEOUT, TIMEOUT_ENV, stream_timeout

_SPEC = importlib.util.spec_from_file_location(
    'make_consensus_configs', Path(__file__).parent.parent / 'scripts' / 'make_consensus_configs.py')
assert _SPEC is not None
assert _SPEC.loader is not None
consensus = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(consensus)


def test_the_time_limit_comes_from_the_environment_not_the_grid(monkeypatch) -> None:
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    assert stream_timeout() == DEFAULT_STREAM_TIMEOUT == 5400
    monkeypatch.setenv(TIMEOUT_ENV, '86400')
    assert stream_timeout() == 86400


def _generate(dataset: str, out: Path, monkeypatch) -> dict[str, dict]:
    monkeypatch.setattr('sys.argv', ['make_consensus_configs.py', '--dataset', dataset,
                                     '--out-dir', str(out)])
    consensus.main()
    return {path.stem: yaml.safe_load(path.read_text()) for path in out.glob('*.yaml')}


def test_the_extension_adds_streams_and_keeps_the_existing_ones(tmp_path, monkeypatch) -> None:
    configs = _generate('advogato', tmp_path, monkeypatch)

    assert {f'advogato_consensus_tau{t}_s{s}' for t in (50, 70) for s in range(8)} == set(configs)
    grid = configs['advogato_consensus_tau50_s0']['grid']
    assert grid['n_runs'] == [8, 16, 32, 64, 128, 256, 512, 1024]
    assert 'timeout' not in grid, 'a timeout axis would change every completed cell id'


def test_the_existing_advogato_grid_is_only_extended(tmp_path, monkeypatch) -> None:
    """Every value in the committed config's grid survives, so its completed settings resume."""
    new = _generate('advogato', tmp_path, monkeypatch)['advogato_consensus_tau50_s0']
    old = yaml.safe_load(Path('configs/consensus/advogato_consensus_tau50_s0.yaml').read_text())

    for key, values in old['grid'].items():
        assert set(values) <= set(new['grid'][key]), key
    assert old['random_seed_base'] == new['random_seed_base']
    assert old['dataset'] == new['dataset']


def test_the_planted_consensus_graphs_are_scored_against_their_cover(tmp_path, monkeypatch) -> None:
    configs = _generate('lfr-mu50-on300', tmp_path, monkeypatch)

    assert len(configs) == 16
    assert all(c['dataset'] == 'lfr:lfr_mu50_on300_om2' for c in configs.values())


def test_each_cell_is_submitted_at_its_own_wall_clock_tier(tmp_path, monkeypatch) -> None:
    """Only the settings whose estimated time needs the `intermediate` partition are submitted there."""
    _generate('enron', tmp_path, monkeypatch)
    lines = (tmp_path / 'SUBMIT_enron.sh').read_text().splitlines()
    submits = [line for line in lines if 'sbatch' in line]

    spec = consensus.DATASETS['enron']
    for line in submits:
        array = line.split('--array=')[1].split()[0]
        walltime = line.split(' -t ')[1].split()[0]
        tau = 0.5 if 'tau50' in line else 0.7
        for index in map(int, array.split(',')):
            n_runs = spec['n_runs'][index - 1]
            hours = consensus._task_hours(n_runs, tau, spec)  # noqa: SLF001
            assert consensus._walltime(hours) == walltime  # noqa: SLF001
        assert ('-p intermediate' in line) == (walltime in ('7-00:00', '14-00:00'))
        assert 'COVERCHECKS_OSLOM_TIMEOUT=86400' in line
    covered = sorted(int(i) for line in submits if 'tau50' in line
                     for i in line.split('--array=')[1].split()[0].split(','))
    assert covered == list(range(1, len(spec['n_runs']) + 1))


def test_every_stream_submits_every_cell_it_has_not_done(tmp_path, monkeypatch) -> None:
    """Completion is per stream, so the added streams 4-7 submit their whole ladder and the others skip `done`."""
    _generate('advogato', tmp_path, monkeypatch)
    spec = consensus.DATASETS['advogato']
    submitted: dict[tuple[str, int], set[int]] = {}
    for line in (tmp_path / 'SUBMIT_advogato.sh').read_text().splitlines():
        if line.startswith('for s in '):
            members = [int(x) for x in line.removeprefix('for s in ').removesuffix('; do').split()]
        if 'sbatch' in line:
            tau = 'tau50' if 'tau50' in line else 'tau70'
            cells = {int(i) for i in line.split('--array=')[1].split()[0].split(',')}
            for stream in members:
                submitted.setdefault((tau, stream), set()).update(cells)

    ladder = set(range(1, len(spec['n_runs']) + 1))
    finished = {i for i, n in enumerate(spec['n_runs'], start=1) if n in spec['done']}
    for tau in ('tau50', 'tau70'):
        for stream in range(spec['streams']):
            expected = ladder - finished if stream < 4 else ladder
            assert submitted[(tau, stream)] == expected, (tau, stream)


def test_the_enron_ladder_keeps_the_cells_already_run_and_stops_at_256() -> None:
    """The Enron ladder keeps its finished settings (8-64 runs), so they resume, and stops at 256."""
    spec = consensus.DATASETS['enron']
    assert spec['n_runs'][:4] == [8, 16, 32, 64]
    assert max(spec['n_runs']) == 256
    assert spec['streams'] == 8


# `scripts/slurm/sweep.sbatch`'s own request, which a submission inherits unless it overrides it
_DEFAULT_MEM_PER_CPU_GB = 8

# the most memory per task a submission is accepted with (16 cores x 8G, on `shared`)
# 256 GB (32 cores x 8G) is refused, so raise this only with the node memory in hand
# (`sinfo -p shared -o "%n %c %m"`)
_ACCEPTED_TASK_MEM_GB = 128


def _task_mem_gb(spec: dict) -> float:
    """Return the memory a task of this dataset requests, as `_memory_option` renders it."""
    option = consensus._memory_option(spec).strip()  # noqa: SLF001
    per_cpu = option.removeprefix('--mem-per-cpu=') if option else f'{_DEFAULT_MEM_PER_CPU_GB}G'
    value = float(per_cpu[:-1]) / (1024 if per_cpu.endswith('M') else 1)
    return spec['cores'] * value


def test_no_dataset_asks_a_task_for_more_memory_than_a_submission_has_been_given() -> None:
    for dataset, spec in consensus.DATASETS.items():
        assert _task_mem_gb(spec) <= _ACCEPTED_TASK_MEM_GB, (dataset, spec['cores'], _task_mem_gb(spec))


def test_a_measured_peak_is_covered_with_headroom() -> None:
    """Each measured peak RSS (from sacct) is covered by `PEAK_HEADROOM` and no more."""
    measured = {d: s for d, s in consensus.DATASETS.items() if 'peak_rss_gb' in s}
    assert {'advogato', 'enron', 'email-eu-core'} <= measured.keys()
    for dataset, spec in measured.items():
        ratio = _task_mem_gb(spec) / spec['peak_rss_gb']
        assert consensus.PEAK_HEADROOM <= ratio < consensus.PEAK_HEADROOM + 0.01, (dataset, ratio)


def test_the_memory_override_reaches_every_enron_submission() -> None:
    spec = consensus.DATASETS['enron']
    lines = [line for line in consensus.submit_lines(spec, Path('configs/consensus')) if 'sbatch' in line]
    assert lines
    assert all(f'-c 32 {consensus._memory_option(spec)}' in line for line in lines), lines  # noqa: SLF001


# ---------------------------------------------------------------------------
# the rerun with oslom_undir
# ---------------------------------------------------------------------------


def _rerun(dataset: str, out: Path, monkeypatch, *extra: str) -> dict[str, dict]:
    # an empty runs directory unless one is given, so the repository's own runs/ does not decide what is submitted
    runs = () if '--runs-dir' in extra else ('--runs-dir', str(out / 'no-runs'))
    monkeypatch.setattr('sys.argv', ['make_consensus_configs.py', '--dataset', dataset, '--undirected',
                                     '--out-dir', str(out), *runs, *extra])
    consensus.main()
    return {path.stem: yaml.safe_load(path.read_text()) for path in out.glob('*.yaml')}


def test_a_rerun_is_the_published_design_under_new_names_with_the_flag(tmp_path, monkeypatch) -> None:
    configs = _rerun('advogato', tmp_path, monkeypatch)
    published = yaml.safe_load(Path('configs/consensus/advogato_consensus_tau50_s3.yaml').read_text())

    assert set(configs) == {f'advogato_undir_consensus_tau{t}_s{s}' for t in (50, 70) for s in range(8)}
    rerun = configs['advogato_undir_consensus_tau50_s3']
    assert rerun['grid'].pop('oslom_undir') == [True]
    assert rerun['grid'] == published['grid']
    assert rerun['random_seed_base'] == published['random_seed_base']
    assert (tmp_path / 'SUBMIT_advogato_undir.sh').exists()


def test_the_enron_rerun_ladder_and_thresholds_can_be_cut(tmp_path, monkeypatch) -> None:
    configs = _rerun('enron', tmp_path, monkeypatch, '--max-runs', '32', '--taus', '0.7')
    assert set(configs) == {f'enron_undir_consensus_tau70_s{s}' for s in range(8)}
    assert all(c['grid']['n_runs'] == [8, 16, 32] for c in configs.values())
    assert all(c['dataset_options'] == {'internal_only': True, 'min_weight': 1} for c in configs.values())


def test_rerun_wall_clocks_cover_the_published_stragglers_and_stay_on_shared(tmp_path) -> None:
    """Wall clocks cover a 45 h straggler at 32 runs and a 64-run setting that one stream never finished."""
    spec = consensus.undirected_spec('enron', max_runs=64)
    for stream in range(8):
        run = tmp_path / f'enron_consensus_tau50_s{stream}'
        run.mkdir()
        rows = [(8, 3.0), (32, 45.0 if stream == 2 else 4.5)] + ([(64, 9.0)] if stream else [])
        (run / 'results.csv').write_text('tau,n_runs,runtime_seconds\n'
                                         + ''.join(f'0.5,{n},{h * 3600}\n' for n, h in rows))
    published = consensus.published_hours(spec, tmp_path)

    assert consensus.rerun_walltime(32, 0.5, spec, published) == '3-00:00', '1.5 x 45 h'
    assert consensus.rerun_walltime(64, 0.5, spec, published) == '3-00:00', 'stream 0 never finished it'
    lines = consensus.rerun_submit_lines(spec, tmp_path, published)
    assert not any('intermediate' in line for line in lines)
    assert all(' -t ' in line and line.split(' -t ')[1].split()[0] in dict(map(reversed, consensus.SHARED_TIERS))
               for line in lines if 'sbatch' in line)


def test_a_rerun_never_writes_the_published_configs(tmp_path, monkeypatch) -> None:
    _rerun('lfr-mu50-on300', tmp_path, monkeypatch)
    assert not any('undir' not in path.name for path in tmp_path.iterdir())


def test_the_enron_rerun_takes_a_ladder_per_threshold(tmp_path, monkeypatch) -> None:
    """The ladder runs to 256 at tau 0.7 and to 32 at tau 0.5."""
    configs = _rerun('enron', tmp_path, monkeypatch, '--max-runs', '0.5:32', '0.7:256')

    assert {c['grid']['n_runs'][-1] for n, c in configs.items() if 'tau50' in n} == {32}
    assert {c['grid']['n_runs'][-1] for n, c in configs.items() if 'tau70' in n} == {256}
    assert all(c['max_tasks'] == len(c['grid']['n_runs']) for c in configs.values())
    script = (tmp_path / 'SUBMIT_enron_undir.sh').read_text()
    assert 'enron_undir_consensus_tau50_s$s' in script
    assert 'enron_undir_consensus_tau70_s$s' in script
    ladder = next(c['grid']['n_runs'] for n, c in configs.items() if 'tau50' in n)
    arrays = [line.split('--array=')[1].split()[0] for line in script.splitlines() if 'sbatch' in line and 'tau50' in line]
    assert sorted(ladder[int(i) - 1] for a in arrays for i in a.split(',')) == [8, 16, 32], 'nothing past 32 at tau 0.5'


def _measured(tmp_path: Path, cells: dict[tuple[float, int], list[float]]) -> None:
    """Write a rerun's results.csv per stream, with `cells` mapping (tau, n_runs) to each stream's hours."""
    for (tau, n_runs), hours in cells.items():
        for stream, h in enumerate(hours):
            run = tmp_path / f'enron_undir_consensus_tau{round(tau * 100)}_s{stream}'
            run.mkdir(exist_ok=True)
            path = run / 'results.csv'
            head = '' if path.exists() else 'tau,n_runs,runtime_seconds\n'
            path.write_text((path.read_text() if path.exists() else '') + head + f'{tau},{n_runs},{h * 3600}\n')


def test_an_unrun_rerun_cell_is_costed_from_the_other_threshold_at_the_worst_ratio(tmp_path) -> None:
    spec = consensus.undirected_spec('enron')
    _measured(tmp_path, {(0.5, 8): [4.0] * 8, (0.5, 32): [6.0] * 8,
                         (0.7, 8): [2.0] * 8, (0.7, 32): [4.0] * 8, (0.7, 64): [5.0] * 8})
    measured = consensus.rerun_hours(spec, tmp_path)

    assert consensus.measured_estimate(32, 0.5, measured) == 6.0, 'a cell run is its own estimate'
    assert consensus.measured_estimate(64, 0.5, measured) == 10.0, '5 h x the 8-run ratio of 2'
    assert consensus.measured_estimate(128, 0.5, measured) is None, 'nothing ran 128 at either threshold'


def test_a_rerun_extension_submits_only_the_new_cells_at_their_own_task_index(tmp_path) -> None:
    """The tau 0.5 ladder runs to 256, with tasks 1-3 done on every stream."""
    spec = consensus.undirected_spec('enron')
    tau50 = {(0.5, n): [4.8] * 8 for n in (8, 16, 32)}
    tau70 = {(0.7, n): [h] * 8 for n, h in ((8, 2.9), (16, 2.6), (32, 2.6), (64, 5.2), (128, 10.1), (256, 19.7))}
    _measured(tmp_path, tau50 | tau70)
    measured = consensus.rerun_hours(spec, tmp_path)
    # the published tau 0.5 times, up to 71 h with oslom_dir, do not set the clock
    published = {(0.5, n): [71.0] * 8 for n in (64, 128, 256)}
    lines = consensus.rerun_submit_lines(spec, tmp_path, published, measured)
    submitted = [line for line in lines if 'sbatch' in line]

    assert [line.split('--array=')[1].split()[0] for line in submitted] == ['4', '5', '6']
    assert all('tau50' in line for line in submitted), 'every tau 0.7 cell is done'
    assert [line.split(' -t ')[1].split()[0] for line in submitted] == ['1-00:00', '2-00:00', '3-00:00']


def test_a_rerun_cell_some_stream_has_not_finished_is_resubmitted(tmp_path) -> None:
    spec = consensus.undirected_spec('enron', max_runs=8)
    _measured(tmp_path, {(0.5, 8): [4.0] * 7, (0.7, 8): [2.0] * 8})
    measured = consensus.rerun_hours(spec, tmp_path)

    assert consensus.rerun_done(spec, measured) == {(0.7, 8)}
    lines = consensus.rerun_submit_lines(spec, tmp_path, {}, measured)
    assert [line for line in lines if 'sbatch' in line and 'tau50' in line]
    assert not [line for line in lines if 'sbatch' in line and 'tau70' in line]


def test_a_tagged_rerun_gets_fresh_names_and_is_costed_from_the_undir_cells() -> None:
    """A tagged repeat writes to new directories and is costed from the completed `_undir` settings.

    Without the tag, a repeat would resume into the `_undir` directories and find every setting done.
    """
    spec = consensus.undirected_spec('advogato', max_runs=128, tag='c17')
    assert spec['name'] == 'advogato_undir_c17_consensus_tau{tau}_s{stream}'
    assert spec['published'] == 'advogato_undir_consensus_tau{tau}_s{stream}'
    assert spec['n_runs'] == [8, 16, 32, 64, 128]
    untagged = consensus.undirected_spec('advogato', max_runs=128)
    assert untagged['name'] == 'advogato_undir_consensus_tau{tau}_s{stream}'
    assert untagged['published'] == 'advogato_consensus_tau{tau}_s{stream}'


def test_every_submission_line_retains_the_stream_it_submits() -> None:
    """The printed sbatch lines export COVERCHECKS_CONSENSUS_RETAIN into the run directory itself."""
    spec = consensus.undirected_spec('advogato', max_runs=128, tag='c17')
    lines = consensus.rerun_submit_lines(spec, Path('configs/consensus'), {}, {})
    submits = [line for line in lines if 'sbatch' in line]
    assert submits
    for line in submits:
        assert 'COVERCHECKS_CONSENSUS_RETAIN=runs/advogato_undir_c17_consensus_' in line
        assert '/iterations ' in line
