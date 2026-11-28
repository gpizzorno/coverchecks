"""Tests for the cluster job generator `scripts/make_realdata_jobs.py`.

Each job writes its own file, and a control can move only a weighted configuration, so no two jobs share an output,
every (dataset, configuration, control, depth) of the design is present exactly once, and no control is spent on an
unweighted configuration.
"""

from __future__ import annotations

import importlib.util
import shlex
from collections import Counter
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    'make_realdata_jobs', Path(__file__).parent.parent / 'scripts' / 'make_realdata_jobs.py')
assert _SPEC is not None
assert _SPEC.loader is not None
jobs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(jobs)


def _args(line: str) -> list[str]:
    return shlex.split(line.split('scripts/slurm/script.sbatch ', 1)[1])


def _flag(args: list[str], name: str) -> list[str]:
    """Return every value that follows `name`, up to the next flag."""
    if name not in args:
        return []
    start = args.index(name) + 1
    end = next((i for i in range(start, len(args)) if args[i].startswith('--')), len(args))
    return args[start:end]


def test_no_two_jobs_share_an_output() -> None:
    outs = [out for out, _, _ in jobs.c3_jobs() + jobs.c6_jobs()]
    assert len(outs) == len(set(outs))
    for out, _, line in jobs.c3_jobs() + jobs.c6_jobs():
        assert _flag(_args(line), '--out') == [out]


def test_c3_covers_every_arm_control_and_depth_once() -> None:
    seen = Counter()
    for _, _, line in jobs.c3_jobs():
        args = _args(line)
        [arm] = _flag(args, '--arms')
        control = ('constant' if '--constant-weights' in args
                   else f"perm{_flag(args, '--permute-weights')[0]}"
                   if '--permute-weights' in args else 'real')
        depth = tuple(_flag(args, '--oslom-runs') + _flag(args, '--oslom-higher-runs'))
        seen[(_flag(args, '--preset')[0], arm, control, depth)] += 1
        assert _flag(args, '--seeds') == [str(s) for s in range(42, 62)]
        assert '--keep-covers' in args

    assert set(seen.values()) == {1}
    for preset in ('enron', 'enron-full', 'advogato'):
        for control in ('real', 'perm1', 'perm2', 'perm3', 'perm4', 'perm5', 'constant'):
            assert seen[(preset, 'weighted:oslom', control, ('3',))] == 1
            assert seen[(preset, 'weighted:oslom', control, ('10', '50'))] == 1
            assert seen[(preset, 'weighted:slpa', control, ())] == 1
        assert seen[(preset, 'unweighted:oslom', 'real', ('3',))] == 1
        assert seen[(preset, 'unweighted:slpa', 'real', ())] == 1
    unweighted_controls = {c for (_, arm, c, _) in seen if arm.startswith('unweighted')}
    assert unweighted_controls == {'real'}, 'a control cannot move an arm that strips the weights'


def test_c6_runs_every_rule_at_every_depth_on_one_connector() -> None:
    seen = set()
    for _, hours, line in jobs.c6_jobs():
        args = _args(line)
        assert _flag(args, '--connector') == [jobs.HUB_CONNECTOR]
        # the per-call limit leaves room for OSLOM's slowest call, so a 20/50 job survives its first call
        per_call = hours * 3600 / (len(jobs.SEEDS) + 1)
        assert int(_flag(args, '--timeout')[0]) >= 10 * per_call
        [rule] = _flag(args, '--rules')
        seen.add((tuple(_flag(args, '--oslom-runs') + _flag(args, '--oslom-higher-runs')), rule))
    depths = {('3',), ('5',), ('10',), ('10', '50'), ('20', '50')}
    assert seen == {(d, str(r)) for d in depths for r in range(1, 7)}


def test_long_jobs_go_to_the_intermediate_partition() -> None:
    assert jobs.walltime(1.0) == ('0-08:00', '')
    assert jobs.walltime(28.0) == ('3-00:00', '')
    time, partition = jobs.walltime(40.0)
    assert partition == '-p intermediate '
    assert int(time.split('-')[0]) * 24 >= 40.0 * jobs.HEADROOM


def test_c11_runs_both_depths_with_every_level_kept() -> None:
    jobs_c11 = jobs.c11_jobs()
    depths = {tuple(_flag(_args(line), '--oslom-runs')) for _, _, line in jobs_c11}
    assert depths == {(), ('3',)}, "OSLOM default 10/50 and the criteria paper's Enron 3/3"
    assert all('--keep-covers' in _args(line) for _, _, line in jobs_c11)
    assert all('eval_mall_enron.py' in line for _, _, line in jobs_c11)


def test_c10_covers_every_cell_of_their_design_once() -> None:
    seen = set()
    for out, _, line in jobs.c10_jobs():
        args = _args(line)
        seen.add(tuple(_flag(args, name)[0] for name in ('--gamma', '--beta', '--k', '--sizes', '--mu')))
        assert out in line
    assert len(seen) == 4 * 3 * 2 * 6
    assert {(g, b) for g, b, *_ in seen} == {('2', '1'), ('2', '2'), ('3', '1'), ('3', '2')}
    assert {mu for *_, mu in seen} == {'0.1', '0.2', '0.3', '0.4', '0.5', '0.6'}


def _limit_hours(line: str) -> float:
    days, clock = line.split(' -t ', 1)[1].split()[0].split('-')
    return int(days) * 24 + int(clock.split(':')[0])


def test_the_c10_and_c11_reruns_never_write_over_the_first_runs() -> None:
    """The reruns write under `_undir/`, apart from the runs through `oslom_dir` on two arcs per edge."""
    outs = [out for out, _, _ in jobs.c10_jobs() + jobs.c11_jobs()]
    assert all(out.startswith(('runs/c10_undir/', 'runs/c11_undir/')) for out in outs), outs[:3]


def test_c10_is_timed_from_the_undirected_binary_and_stays_on_shared() -> None:
    limits = [_limit_hours(line) for _, _, line in jobs.c10_jobs()]
    slowest = max(jobs.C10_GRAPH_SECONDS.values()) * jobs.LAPTOP_TO_CLUSTER * 10 / 3600
    assert min(limits) >= 2 * slowest, 'every cell has twice the slowest cell its estimate allows'
    assert max(limits) <= 72, 'every cell stays on shared (holy7c)'


def test_c15_times_every_method_on_every_new_rung() -> None:
    seen = set()
    for _, _, line in jobs.c15_jobs():
        args = _args(line)
        assert '--large' in args
        assert int(_flag(args, '--timeout')[0]) >= 48 * 3600, 'limits of 48 h or more'
        [method] = _flag(args, '--methods')
        for size in _flag(args, '--sizes'):
            for seed in _flag(args, '--seeds') or ['42', '43', '44']:
                seen.add((method, _flag(args, '--prefix')[0], size, seed))
    for method in jobs.TIMING_50K:
        for size in ('100000', '200000', '500000'):
            assert {(method, 'scale_', size, s) for s in ('42', '43', '44')} <= seen
        for degree in (10, 30, 60):
            for size in ('10000', '50000'):
                assert (method, f'scale_k{degree}_', size, '42') in seen


def test_the_c15_calibration_reruns_exactly_the_second_series_cells_on_shared() -> None:
    """Every measurement in `runs/c15/` timed on `holy8a` is re-timed into new files in `shared`, on `holy7c`."""
    import json  # noqa: PLC0415

    hosts = json.loads((Path(__file__).parent.parent / 'runs' / 'timing_hosts.json').read_text())['cells']
    second = {(e['stem'], str(e['seed'])) for name, entries in hosts.items() if name.startswith('c15/')
              for e in entries if e['series'] != 'holy7c'}
    planned = set()
    for out, _, line in jobs.c15_calibration_jobs():
        assert ' -p shared ' in line, line
        assert out.startswith('runs/c15cal/'), 'never over the files in runs/c15/'
        args = _args(line)
        assert _flag(args, '--methods') == ['OSLOM']
        assert _flag(args, '--timeout') == [str(jobs.TIMING_CALL_LIMIT)], 'the same limit as runs/c15/'
        prefix = _flag(args, '--prefix')[0]
        for size in _flag(args, '--sizes'):
            stem = f'{prefix}lfr_mu30_on{int(size) // 10}_om2'
            planned |= {(stem, seed) for seed in _flag(args, '--seeds') or ['42', '43', '44']}
    assert planned == second


def test_c24_times_coda_on_every_rung_of_the_ladders_in_shared() -> None:
    """CoDA is timed on the original ladder, the size rungs at three seeds, and both sizes of each density rung."""
    outs, seen = [], set()
    for out, _, line in jobs.c24_timing_jobs():
        assert out.startswith('runs/c24/'), out
        assert '-p intermediate' not in line, '`intermediate` is holy8a only'
        args = _args(line)
        assert _flag(args, '--methods') == ['CoDA']
        assert _flag(args, '--out') == [out]
        outs.append(out)
        if '--large' not in args:
            seen.add('ladder')
            continue
        assert _flag(args, '--timeout') == [str(jobs.FAMILY_CALL_LIMIT)]
        for size in _flag(args, '--sizes'):
            for seed in _flag(args, '--seeds') or ['42', '43', '44']:
                seen.add((_flag(args, '--prefix')[0], size, seed))
    assert len(outs) == len(set(outs))
    assert 'ladder' in seen
    for size in ('100000', '200000', '500000'):
        assert {('scale_', size, s) for s in ('42', '43', '44')} <= seen
    for degree in (10, 30, 60):
        for size in ('10000', '50000'):
            assert (f'scale_k{degree}_', size, '42') in seen
