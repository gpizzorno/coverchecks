#!/usr/bin/env python3
r"""Total the cluster compute from the scheduler's accounting table.

python scripts/eval_compute_total.py            # runs/compute_total.json

"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# job names left out of the total: one stray `sbatch --wrap`
OTHER_WORK = re.compile(r'^wrap$')
# per-element logs: queue_<job>_<element>.out, script_<job>.out
_ELEMENT_LOG = re.compile(r'^(?:queue_(\d+)_(\d+)|script_(\d+))\.out$')


def elapsed_hours(value: str) -> float:
    """Parse sacct's Elapsed: [D-]HH:MM:SS, with fractional seconds tolerated."""
    match = re.fullmatch(r'(?:(\d+)-)?(\d+):(\d\d):(\d\d(?:\.\d+)?)', value.strip())
    if match is None:
        msg = f'unparseable Elapsed value {value!r}'
        raise ValueError(msg)
    days, hours, minutes, seconds = match.groups()
    return (int(days or 0) * 24 + int(hours)) + int(minutes) / 60 + float(seconds) / 3600


def _script_args(path: Path) -> str | None:
    """Return a script log's `script=... args=...` header line, which states the job's script and arguments."""
    with path.open(errors='replace') as handle:
        for line in handle:
            if line.startswith('script='):
                return line.strip()
    return None


def _reconcile_script_arrays(
    missing: list[str],
    seen: set[str],
    logs_dir: Path,
) -> tuple[list[str], dict[str, int], set[int]]:
    """Match the logs of a `script.sbatch` job array to the array's rows, task for task.

    Returns:
        The elements still without a row, array id -> tasks reconciled, and the raw job ids of the reconciled
        logs, to be kept out of the id-range check: a task's raw id can exceed every id recorded in the table.

    """
    tasks: dict[str, int] = defaultdict(int)
    for job_id in seen:
        if (match := re.fullmatch(r'(\d+)_\d+', job_id)) is not None:
            tasks[match.group(1)] += 1
    unmatched = {element for element in missing if '_' not in element}
    by_args: dict[str, list[str]] = defaultdict(list)
    for element in unmatched:
        if (line := _script_args(logs_dir / f'script_{element}.out')) is not None:
            by_args[line].append(element)
    reconciled: dict[str, int] = {}
    raw_ids: set[int] = set()
    for array, count in sorted(tasks.items()):
        path = logs_dir / f'script_{array}.out'
        if array not in unmatched or not path.is_file():
            continue
        group = by_args.get(_script_args(path) or '', [])
        if len(group) == count:
            reconciled[array] = count
            unmatched -= set(group)
            raw_ids |= {int(element) for element in group}
    still = sorted(element for element in missing if '_' in element or element in unmatched)
    return still, reconciled, raw_ids


def _coverage(logs_dir: Path, seen: set[str]) -> tuple[list[str], list[str], dict[str, int], tuple[int, int] | None]:
    """Return the logged elements, those without a row, the reconciled script arrays, and the logs' id range.

    The range leaves out the reconciled logs' raw ids (:func:`_reconcile_script_arrays`).
    """
    elements = [
        f'{m[1]}_{m[2]}' if m[1] else m[3]
        for path in logs_dir.iterdir()
        if (m := _ELEMENT_LOG.match(path.name)) is not None
    ]
    missing = sorted(element for element in elements if element not in seen)
    missing, reconciled, reconciled_ids = _reconcile_script_arrays(missing, seen, logs_dir)
    log_ids = sorted(
        {
            int(match.group(1))
            for path in logs_dir.iterdir()
            if path.is_file()
            for match in [re.match(r'[a-z]+_(\d+)', path.name)]
            if match
        }
        - reconciled_ids,
    )
    return elements, missing, reconciled, ((log_ids[0], log_ids[-1]) if log_ids else None)


def main() -> int:
    """Total the accounting table and record its coverage against the queue logs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--table', type=Path, default=Path('logs/sacct_usage.tsv'))
    parser.add_argument('--logs-dir', type=Path, default=Path('logs'))
    parser.add_argument('--out', type=Path, default=Path('runs/compute_total.json'))
    args = parser.parse_args()

    lines = args.table.read_text().splitlines()
    header = lines[0].split('|')
    expected = ['JobID', 'JobName', 'ReqMem', 'MaxRSS', 'NCPUS', 'Elapsed', 'State']
    if header != expected:
        msg = f'unexpected columns {header}. The totals below assume {expected}'
        raise SystemExit(msg)

    by_name: dict[str, float] = defaultdict(float)
    by_state: dict[str, float] = defaultdict(float)
    excluded: dict[str, float] = defaultdict(float)
    jobs = 0
    ids = []
    seen: set[str] = set()
    for line in lines[1:]:
        job_id, name, _req, _rss, ncpus, elapsed, state = line.split('|')
        if '.' in job_id:  # a step (.batch, .extern): its elapsed repeats the allocation's
            continue
        if job_id in seen:  # a chunked sacct pull without its dedupe step would double-count
            msg = f'duplicate allocation row for job {job_id}. Keep one allocation row per job'
            raise SystemExit(msg)
        seen.add(job_id)
        # the id range asks whether the table spans the logs, so it reads every allocation row, excluded ones too
        ids.append(int(job_id.split('_')[0]))
        if OTHER_WORK.match(name):
            excluded[name] += int(ncpus) * elapsed_hours(elapsed)
            continue
        jobs += 1
        hours = int(ncpus) * elapsed_hours(elapsed)
        by_name[name] += hours
        # 'CANCELLED by <uid>' and friends fold into their first word
        by_state[state.split()[0]] += hours

    table_range = (min(ids), max(ids))
    elements, missing, reconciled, logs_range = _coverage(args.logs_dir, seen)
    spans = (table_range[0] <= logs_range[0] and table_range[1] >= logs_range[1]) if logs_range else bool(reconciled)
    coverage_complete = spans and not missing

    total = sum(by_state.values())
    payload = {
        'table': str(args.table),
        'jobs': jobs,
        'core_hours_total': total,
        'core_hours_by_name': dict(sorted(by_name.items(), key=lambda kv: -kv[1])),
        'core_hours_by_state': dict(sorted(by_state.items(), key=lambda kv: -kv[1])),
        'table_job_id_range': table_range,
        'logs_job_id_range': logs_range,
        'coverage_complete': coverage_complete,
        'logged_elements_missing': missing,
        'script_arrays_reconciled': reconciled,
        'excluded': {
            'reason': 'a stray sbatch --wrap job (OTHER_WORK by job name)',
            'core_hours_by_name': dict(sorted(excluded.items(), key=lambda kv: -kv[1])),
            'core_hours_total': sum(excluded.values()),
        },
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    _print_summary(payload, len(elements))
    print(f'wrote {args.out}')
    return 0


def _print_summary(payload: dict, logged: int) -> None:
    """Print the total, its coverage, and the work left out."""
    excluded = payload['excluded']
    print(
        f'{payload["jobs"]} allocations, {payload["core_hours_total"]:,.0f} core-hours '
        f'({", ".join(f"{state} {hours:,.0f}" for state, hours in payload["core_hours_by_state"].items())})',
    )
    table_range, logs_range = payload['table_job_id_range'], payload['logs_job_id_range']
    logs_span = f'{logs_range[0]}-{logs_range[1]}' if logs_range else 'none outside the reconciled arrays'
    print(
        f'table ids {table_range[0]}-{table_range[1]}, logs {logs_span}, coverage_complete={payload["coverage_complete"]}',
    )
    if reconciled := payload['script_arrays_reconciled']:
        print(f'{sum(reconciled.values())} script-array tasks matched to their raw-id logs in {len(reconciled)} arrays')
    print(
        f'{logged} logged elements, {len(payload["logged_elements_missing"])} without a row. '
        f'{sum(excluded["core_hours_by_name"].values()):,.0f} core-hours of other work left out '
        f'({len(excluded["core_hours_by_name"])} job names)',
    )
    if not payload['coverage_complete']:
        print('  the table does not span the queue logs, so this total is not to be quoted')


if __name__ == '__main__':
    raise SystemExit(main())
