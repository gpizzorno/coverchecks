"""The papers' compute total: whose jobs it counts, and that its table covers every logged element."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = 'JobID|JobName|ReqMem|MaxRSS|NCPUS|Elapsed|State'


def _run(tmp_path: Path, rows: list[str], logs: list[str]) -> dict:
    table, log_dir, out = tmp_path / 'sacct.tsv', tmp_path / 'logs', tmp_path / 'total.json'
    table.write_text('\n'.join([HEADER, *rows]) + '\n')
    log_dir.mkdir()
    for name in logs:
        (log_dir / name).write_text('')
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'eval_compute_total.py'), '--table', str(table),
                    '--logs-dir', str(log_dir), '--out', str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())


def test_a_stray_wrap_job_is_left_out_and_recorded(tmp_path: Path) -> None:
    """The stray `sbatch --wrap` job is left out by name, and the CoDA pilot, run for the comparison paper, counts."""
    total = _run(tmp_path, ['100_1|mltc-queue|8G||1|02:00:00|COMPLETED',
                            '101|coda-ho-1000|8G||4|01:00:00|COMPLETED',
                            '102|wrap|8G||1|03:00:00|COMPLETED'],
                 ['queue_100_1.out'])
    assert total['core_hours_total'] == 6.0  # two of the queue's, four of CoDA's
    assert total['excluded']['core_hours_total'] == 3.0
    assert set(total['excluded']['core_hours_by_name']) == {'wrap'}


def test_a_logged_element_without_a_row_leaves_coverage_incomplete(tmp_path: Path) -> None:
    """A table that spans the logs' id range can still lack elements of an array."""
    rows = ['100_1|mltc-queue|8G||1|01:00:00|COMPLETED', '100_3|mltc-queue|8G||1|01:00:00|COMPLETED']
    total = _run(tmp_path, rows, ['queue_100_1.out', 'queue_100_2.out', 'queue_100_3.out'])
    assert total['logged_elements_missing'] == ['100_2']
    assert total['coverage_complete'] is False


def _run_logged(tmp_path: Path, rows: list[str], logs: dict[str, str]) -> dict:
    """Run as `_run` does, with each log's content given, since a script log's header names what the job ran."""
    table, log_dir, out = tmp_path / 'sacct.tsv', tmp_path / 'logs', tmp_path / 'total.json'
    table.write_text('\n'.join([HEADER, *rows]) + '\n')
    log_dir.mkdir()
    for name, text in logs.items():
        (log_dir / name).write_text(text)
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'eval_compute_total.py'), '--table', str(table),
                    '--logs-dir', str(log_dir), '--out', str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())


_ARRAY_ROWS = [f'200_{task}|mltc-script|8G||1|01:00:00|COMPLETED' for task in (1, 2, 3)]
_L51 = 'script=scripts/eval_collapse_methods.py args=--method ego-splitting --suite lfr50k-replicated\n'


def test_a_script_array_logged_by_raw_job_id_is_matched_task_for_task(tmp_path: Path) -> None:
    """`script.sbatch` run as an array names each task's log by its raw job id."""
    total = _run_logged(tmp_path, _ARRAY_ROWS,
                        {'script_200.out': _L51, 'script_205.out': _L51, 'script_207.out': _L51})
    assert total['logged_elements_missing'] == []
    assert total['script_arrays_reconciled'] == {'200': 3}
    assert total['coverage_complete'] is True


def test_a_script_array_short_of_a_log_reconciles_nothing(tmp_path: Path) -> None:
    total = _run_logged(tmp_path, _ARRAY_ROWS, {'script_200.out': _L51, 'script_205.out': _L51})
    assert total['logged_elements_missing'] == ['200', '205']
    assert total['script_arrays_reconciled'] == {}
    assert total['coverage_complete'] is False


def test_another_scripts_log_is_not_counted_into_an_array(tmp_path: Path) -> None:
    other = 'script=scripts/eval_timing.py args=--method OSLOM\n'
    total = _run_logged(tmp_path, _ARRAY_ROWS[:2],
                        {'script_200.out': _L51, 'script_205.out': _L51, 'script_207.out': other})
    assert total['script_arrays_reconciled'] == {'200': 2}
    assert total['logged_elements_missing'] == ['207']

