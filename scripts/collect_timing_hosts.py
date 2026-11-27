#!/usr/bin/env python3
"""Record which cluster node ran every timing cell, from the jobs' logs.

python scripts/collect_timing_hosts.py    # writes runs/timing_hosts.json

"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from coverchecks.benchmarks import LFR_DIR, LFR_LARGE_DIR
from coverchecks.benchmarks.lfr import load_lfr

# every file the timing tables read
TIMING_FILES = (
    'timing.json',
    'c15/timing_*.json',
    'c15cal/timing_*.json',
    'c20/timing_*.json',
    'c20cal/timing_*.json',
    'c24/timing_*.json',
    'c29/timing_*.json',
    'c34/timing_*.json',
    'l58/timing_*.json',
)

_HOST = re.compile(r'^host=(?P<host>\S+) job=(?P<job>\d+)')
_OUT = re.compile(r'--out (?P<out>\S+)')
_STEM = re.compile(r'^(?P<stem>\S+): [\d,]+ nodes, [\d,]+ edges$')
_CELL = re.compile(r'^  (?P<method>\S.*?)\s+seed (?P<seed>\d+)\s+(?P<seconds>[\d.]+)s\s+k=')
# a cell that reached its job's timeout prints the timeout, not the seconds the row records
_TIMEOUT = re.compile(r'^  (?P<method>\S.*?)\s+seed (?P<seed>\d+)\s+TIMED OUT at (?P<timeout>\d+)s$')


def series(host: str) -> str:
    """Return the node series a hostname belongs to, e.g. ``holy7c`` for ``holy7c24502`` with or without its domain."""
    match = re.match(r'([a-z]+\d+[a-z]+)', host)
    if match is None:
        msg = f'{host!r} does not name a node series'
        raise ValueError(msg)
    return match.group(1)


def _jobs(logs: Path) -> list[dict[str, Any]]:
    """Return every `eval_timing.py` job in the logs, with the cells it timed, oldest job first."""
    jobs = []
    for path in sorted(logs.glob('script_*.out')):
        lines = path.read_text(errors='replace').splitlines()
        script = next((line for line in lines if line.startswith('script=')), '')
        if 'eval_timing.py' not in script:
            continue
        out = _OUT.search(script)
        host = next((m for m in map(_HOST.match, lines) if m), None)
        if host is None:
            msg = f'{path} names no host'
            raise ValueError(msg)
        cells, timeouts, stem = {}, {}, None
        for line in lines:
            if (m := _STEM.match(line)) is not None:
                stem = m['stem']
            elif (m := _CELL.match(line)) is not None and stem is not None:
                cells[(m['method'].strip(), stem, int(m['seed']))] = float(m['seconds'])
            elif (m := _TIMEOUT.match(line)) is not None and stem is not None:
                timeouts[(m['method'].strip(), stem, int(m['seed']))] = float(m['timeout'])
        # relative to `runs/`
        jobs.append(
            {
                'job': int(host['job']),
                'host': host['host'].split('.')[0],
                'out': re.sub(r'^(?:.*/)?runs/', '', out['out']) if out else 'timing.json',
                'cells': cells,
                'timeouts': timeouts,
            },
        )
    return sorted(jobs, key=lambda job: job['job'])


def collect(runs: Path, logs: Path) -> dict[str, list[dict[str, Any]]]:
    """Return, for every timing file, each row's cell and the node and job that timed it.

    Raises:
        ValueError: if a row is matched by no log line, or by none whose seconds agree.

    """
    jobs = _jobs(logs)
    hosts: dict[str, list[dict[str, Any]]] = {}
    for pattern in TIMING_FILES:
        for path in sorted(runs.glob(pattern)):
            name = str(path.relative_to(runs))
            entries = []
            for row in json.loads(path.read_text()):
                cell = (row['method'], row['stem'], int(row['seed']))
                # the latest job that timed this cell with these seconds
                if row.get('timed_out'):
                    matched = [
                        job
                        for job in jobs
                        if job['out'] == name and cell in job['timeouts'] and row['seconds'] >= job['timeouts'][cell]
                    ]
                else:
                    matched = [
                        job
                        for job in jobs
                        if job['out'] == name
                        and cell in job['cells']
                        and abs(job['cells'][cell] - row['seconds']) < 0.006  # noqa: PLR2004
                    ]
                if not matched:
                    msg = f'{name}: no log line times {cell} at {row["seconds"]} s'
                    raise ValueError(msg)
                job = matched[-1]
                entries.append(
                    {
                        'method': row['method'],
                        'stem': row['stem'],
                        'n_nodes': row['n_nodes'],
                        'seed': row['seed'],
                        'host': job['host'],
                        'series': series(job['host']),
                        'job': job['job'],
                    },
                )
            hosts[name] = entries
    return hosts


def graphs(stems: set[str], data: Path) -> dict[str, dict[str, Any]]:
    """Return the realised properties of every timed graph, measured from the graph and its planted cover."""
    found = {}
    for stem in sorted(stems):
        [path] = [p for d in (LFR_LARGE_DIR, LFR_DIR) if (p := data / d / f'{stem}.json.gz').exists()][:1]
        benchmark = load_lfr(path)
        graph, truth = benchmark.graph, benchmark.ground_truth
        held: dict[Any, set[Any]] = {node: set() for node in graph}
        for community, members in truth.items():
            for node in members:
                held[node].add(community)
        internal = sum(1 for source, target in graph.edges() if held[source] & held[target])
        n_nodes, n_edges = graph.number_of_nodes(), graph.number_of_edges()
        # the mean degree is n_edges / n_nodes and the requested mixing is in the stem, so neither is stored
        found[stem] = {
            'n_nodes': n_nodes,
            'n_edges': n_edges,
            'n_communities': len(truth),
            'realised_mu': 1 - internal / n_edges,
        }
        print(
            f'  {stem}: realised mu {found[stem]["realised_mu"]:.4f}, mean degree {n_edges / n_nodes:.2f}',
            flush=True,
        )
    return found


def main() -> int:
    """Join every timing row to its node, measure every timed graph, and write `runs/timing_hosts.json`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--logs-dir', type=Path, default=Path('logs'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/timing_hosts.json'))
    args = parser.parse_args()
    hosts = collect(args.runs_dir, args.logs_dir)
    stems = {entry['stem'] for entries in hosts.values() for entry in entries}
    args.out.write_text(json.dumps({'cells': hosts, 'graphs': graphs(stems, args.data_dir)}, indent=1))
    rows = [entry for entries in hosts.values() for entry in entries]
    by_series: dict[str, int] = {}
    for entry in rows:
        by_series[entry['series']] = by_series.get(entry['series'], 0) + 1
    print(f'{len(rows)} rows in {len(hosts)} files, on {len({e["host"] for e in rows})} nodes: {by_series}')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
