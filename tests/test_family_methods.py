"""The two families, CPMd and LinkCommunities, in the comparison pipeline.

They are compared in the comparison paper only, but their results enter the same comparison files as the other
methods', so the readers leave them out unless asked. The tests check the default, the comparison paper's opt-in, and
the reading of the families' sweeps and timing files.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks.report import sources

ROOT = Path(__file__).resolve().parents[1]
ALL = sources.SUBSETS[0][0]


def _script(name: str):  # a script loaded as a module
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score(method: str, stem: str, omega: float, *, mu: float = 0.3, overlap: float = 30.0) -> dict:
    return {'method': method, 'stem': stem, 'mu': mu, 'planted_overlap': overlap, 'gt_omega': omega,
            'gt_omega_lottery': omega, 'runs': 5, 'k': 20.0, 'planted_k': 21.0}


@pytest.fixture
def comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write a two-membership comparison with OSLOM, the partition baseline, and both families on three graphs."""
    rows = [_score(method, stem, omega)
            for stem, base in (('a', 0.50), ('b', 0.55), ('c', 0.40))
            for method, omega in (('OSLOM', base + 0.10), (sources.BASELINE, base),
                                  ('CPMd', base - 0.20), ('link communities', base - 0.30))]
    (tmp_path / sources.COMPARISON_SUITES['lfr-om2']).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)


@pytest.mark.usefixtures('comparison')
def test_readers_leave_the_families_out_unless_asked() -> None:
    assert {s.method for s in sources.method_scores()} == {'OSLOM', sources.BASELINE}
    assert {s.method for s in sources.method_scores(methods=sources.COMPARISON_METHODS)} == {
        'OSLOM', sources.BASELINE, 'CPMd', 'link communities'}
    assert [row.method for row in sources.methods_ranked(ALL)] == ['OSLOM']
    assert {row.method for row in sources.methods_ranked(ALL, methods=sources.COMPARISON_METHODS)} == {
        'OSLOM', 'CPMd', 'link communities'}
    assert {row.method for row in sources.protocol_gap()} == {'OSLOM', sources.BASELINE}


@pytest.mark.usefixtures('comparison')
def test_a_family_is_compared_against_the_baseline_when_named() -> None:
    [row] = [c for c in sources.compare_subsets('CPMd') if c.subset == ALL]
    assert row.margin == pytest.approx(-0.20)
    assert row.compared == 3


def test_the_comparison_paper_lists_the_families_after_the_overlapping_methods_and_before_the_baseline() -> None:
    """The two families, then CoDA, then the partition baseline."""
    assert sources.COMPARISON_METHODS == ('OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN', 'CPMd', 'link communities', 'CoDA',
                                   sources.BASELINE)
    from coverchecks.report.common import METHOD_ORDER  # noqa: PLC0415

    expected = (*sources.COMPARISON_METHODS, *sources.SECOND_BASELINES)
    assert expected == METHOD_ORDER, 'the control after the baseline'


def test_every_pooled_suite_reads_the_families_sweeps() -> None:
    """The families' sweeps are read for the first realization and for the replicates, under the `pfam_` prefix."""
    compare = _script('compare_methods')
    pooled = [name for name in compare.SUITES if name.endswith('-replicated')]
    assert len(pooled) == 8  # lfr-om2 to om5, sbm, the two sizes, and the sparse suite
    for name in pooled:
        sweep = compare.SUITES[name]['sweep']
        for method, prefix in compare.FAMILY_SWEEPS.items():
            # the sparse suite runs every method under one prefix, the families amongst them
            expected = f'psp_{compare.SPARSE_SLUGS[method]}' if name == 'lfr-sparse-replicated' else prefix
            assert [glob.startswith(f'{expected}_') for glob in sweep[method]] == [True, True], name
            assert sweep[method][1].startswith(f'{expected}_r[0-9][0-9]_'), name
    assert compare.DEFAULT_SETTINGS['CPMd'] == {'k_rule': 'no-giant'}
    assert compare.DEFAULT_SETTINGS['link communities'] == {'factor': 1.0}


def test_cpmds_rule_and_smallest_clique_are_not_grid_edges() -> None:
    """The no-giant rule is written k = 0, and k = 3 is the smallest clique size, so neither is an edge to continue."""
    grid_edges = _script('compare_methods')._grid_edges  # noqa: SLF001

    def key(k: int, rule: str = 'fixed') -> tuple[tuple[str, object], ...]:
        return (('k', float(k)), ('k_rule', rule))

    scores = {key(k): 0.5 - 0.01 * k for k in range(3, 21)} | {key(0, 'no-giant'): 0.6}
    assert grid_edges(scores, {'k': 0.0, 'k_rule': 'no-giant'}) == {}
    assert grid_edges(scores, {'k': 3.0, 'k_rule': 'fixed'}) == {}
    top = grid_edges(scores, {'k': 20.0, 'k_rule': 'fixed'})
    assert top['k']['edge'] == 'top'
    assert top['k']['inward'] == 19.0


def test_the_timing_hosts_read_an_absolute_output_path(tmp_path: Path) -> None:
    """The families' timing jobs wrote by absolute path, and the host record keys their files relative to `runs/`."""
    collect = _script('collect_timing_hosts')
    log = tmp_path / 'script_1.out'
    log.write_text('script=scripts/eval_timing.py --methods CPMd --resume '
                   '--out /shared/project/coverchecks/c20/runs/c20/timing_cpmd.json\n'
                   'host=holy7c24502.cluster.example.org job=1\n'
                   'scale_lfr_mu30_on100_om2: 1,000 nodes, 12,000 edges\n'
                   '  CPMd    seed 42    0.50s  k=40\n')
    [job] = collect._jobs(tmp_path)  # noqa: SLF001
    assert job['out'] == 'c20/timing_cpmd.json'
    assert job['cells'] == {('CPMd', 'scale_lfr_mu30_on100_om2', 42): 0.5}


def test_a_timed_out_row_is_attributed_to_the_job_that_logged_its_timeout(tmp_path: Path) -> None:
    """On the 50,000-node CPMd measurements the log prints the timeout, and the row the seconds it waited."""
    collect = _script('collect_timing_hosts')
    logs, runs = tmp_path / 'logs', tmp_path / 'runs'
    logs.mkdir()
    (runs / 'c20').mkdir(parents=True)
    (logs / 'script_7.out').write_text('script=scripts/eval_timing.py --methods CPMd --resume '
                                       '--out /shared/project/coverchecks/c20/runs/c20/timing_cpmd_k60_50k_s42.json\n'
                                       'host=holy7c24104.cluster.example.org job=7\n'
                                       'scale_k60_lfr_mu30_on5000_om2: 50,000 nodes, 1,500,000 edges\n'
                                       '  CPMd           seed 42  TIMED OUT at 255600s\n')
    row = {'method': 'CPMd', 'stem': 'scale_k60_lfr_mu30_on5000_om2', 'n_nodes': 50_000, 'seed': 42,
           'seconds': 255660.6, 'timed_out': True}
    (runs / 'c20' / 'timing_cpmd_k60_50k_s42.json').write_text(json.dumps([row]))
    monkey = collect.TIMING_FILES
    try:
        collect.TIMING_FILES = ('c20/timing_*.json',)
        hosts = collect.collect(runs, logs)
    finally:
        collect.TIMING_FILES = monkey
    assert hosts == {'c20/timing_cpmd_k60_50k_s42.json': [
        {'method': 'CPMd', 'stem': 'scale_k60_lfr_mu30_on5000_om2', 'n_nodes': 50_000, 'seed': 42,
         'host': 'holy7c24104', 'series': 'holy7c', 'job': 7}]}
    row['seconds'] = 255000.0  # fewer seconds than the timeout it claims to have reached, so no job accounts for it
    (runs / 'c20' / 'timing_cpmd_k60_50k_s42.json').write_text(json.dumps([row]))
    collect.TIMING_FILES = ('c20/timing_*.json',)
    try:
        with pytest.raises(ValueError, match='no log line times'):
            collect.collect(runs, logs)
    finally:
        collect.TIMING_FILES = monkey


def test_the_familys_timing_files_are_read_only_where_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)
    assert sources.present(sources.FAMILY_TIMING_LADDERS) == ()
    (tmp_path / 'c20').mkdir()
    (tmp_path / 'c20' / 'timing_cpmd.json').write_text('[]')
    assert sources.present(sources.FAMILY_TIMING_LADDERS) == ('c20/timing_cpmd.json',)
    assert 'c20/timing_cpmd_k60_s42.json' in sources.FAMILY_TIMING_FILES
    assert 'c20/timing_cpmd_k60.json' not in sources.FAMILY_TIMING_FILES
