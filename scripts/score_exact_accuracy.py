#!/usr/bin/env python3
"""Score exactly the large-graph accuracy cells.

    python scripts/score_exact_accuracy.py --list > /tmp/covers.txt     # the covers to pull from the cluster
    python scripts/score_exact_accuracy.py --workers 8                   # runs/omega_exact_large.json
    python scripts/compare_methods.py --suite lfr50k-replicated          # then the comparison carries the exact values

On graphs of 10,000 and 50,000 nodes the harness estimates Omega against the planted cover from two million node
pairs wherever enumerating the pairs would need more than 8 GiB (`gt_omega_sampled_seeds`): the coarse settings of
Leiden, CD-DAWN and ego-splitting, whose communities are giant.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from coverchecks.cover_store import cover_file, find_cover, has_covers, prefetch
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.diagnostics import MOMENTS_COST_LIMIT, load_sweep_covers, moments_cost, omega_cost_gib
from coverchecks.metrics import omega_index, omega_index_by_moments

sys.path.insert(0, str(Path(__file__).parent))
import compare_methods as cm

RUNS = Path('runs')
OUT = RUNS / 'omega_exact_large.json'
SUITES = ('lfr10k-replicated', 'lfr50k-replicated')
# where the moments are unaffordable
ENUMERATE_GIB = 32.0
# the reductions whose selected cell is scored exactly
READINGS = ('selected_setting', 'heldout_graph_setting', 'heldout_mu_setting', 'default_setting')


def _sampled_cells() -> list[tuple[Path, str]]:
    """Return (run dir, combination id) for every sampled cell some reading of the large suites selects."""
    cells: set[tuple[Path, str]] = set()
    for suite in SUITES:
        rows = json.loads((RUNS / cm.SUITES[suite]['out']).read_text())['rows']
        dirs = {method: cm.by_graph(RUNS, globs) for method, globs in cm.SUITES[suite]['sweep'].items()}
        for row in rows:
            by_key: dict[Any, tuple[Path, dict[str, str]]] = {}
            for run_dir in dirs[row['method']][row['stem']]:
                names = cm._setting_names(json.loads((run_dir / 'manifest.json').read_text())['grid'])  # noqa: SLF001
                for record in cm._control_rows(list(csv.DictReader((run_dir / 'results.csv').open()))):  # noqa: SLF001
                    by_key[cm._key(record, names)] = (run_dir, record)  # noqa: SLF001
            for reading in READINGS:
                setting = row.get(reading)
                if not setting:
                    continue
                key = tuple(sorted((name, cm._norm(value)) for name, value in setting.items()))  # noqa: SLF001
                run_dir, record = by_key[key]
                if float(record.get('gt_omega_sampled_seeds') or 0) > 0:
                    cells.add((run_dir, record['combination_id']))
    return sorted(cells)


def score(task: tuple[str, str]) -> dict[str, Any]:
    """Score every seed's cover of one cell exactly against the planted cover."""
    run_dir, combination = Path(task[0]), task[1]
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    graph = load_dataset(manifest['dataset'], 'data', manifest.get('dataset_options') or {})
    truth = load_ground_truth(manifest['dataset'], 'data')
    assert truth is not None
    nodes = sorted(graph.nodes())
    # the covers' node ids are JSON object keys, so strings, but the graph's are ints
    seeds = load_sweep_covers(cover_file(run_dir, combination), nodes)
    values, methods = [], []
    for cover in seeds:
        if moments_cost([cover, truth]) <= MOMENTS_COST_LIMIT:
            values.append(omega_index_by_moments(cover, truth, nodes))
            methods.append('moments')
            continue
        _, estimate = omega_cost_gib([cover, truth])
        if estimate > ENUMERATE_GIB:
            msg = (
                f'{run_dir.name} {combination}: neither the moments nor enumeration ({estimate:.1f} GiB) is affordable'
            )
            raise ValueError(msg)
        values.append(omega_index(cover, truth, nodes=nodes))
        methods.append('enumerated')
    [recorded] = [r for r in csv.DictReader((run_dir / 'results.csv').open()) if r['combination_id'] == combination]
    return {
        'run_dir': run_dir.name,
        'combination_id': combination,
        'seeds': len(values),
        'gt_omega': values,
        'method': methods,
        'gt_omega_mean': statistics.fmean(values),
        'gt_omega_max': max(values),
        'recorded_mean': float(recorded['gt_omega_mean']),
        'recorded_sampled_seeds': int(float(recorded['gt_omega_sampled_seeds'])),
    }


def main() -> int:
    """List the covers to pull, or score the listed cells and write them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--list', action='store_true', help='print the cover paths, relative to runs/, and stop')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    cells = _sampled_cells()
    if args.list:
        for run_dir, combination in cells:
            print(f'{run_dir.name}/covers/{combination}.json')
        return 0
    prefetch({d for d, _ in cells if has_covers(d)})
    missing = [f'{d.name}/{c}' for d, c in cells if find_cover(d, c) is None]
    if missing:
        msg = f'{len(missing)} covers are not pulled, e.g. {missing[0]}; run with --list'
        raise SystemExit(msg)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scored = list(pool.map(score, [(str(d), c) for d, c in cells]))
    args.out.write_text(
        json.dumps({'method': 'coverchecks.metrics.omega_index_by_moments', 'cells': scored}, indent=1) + '\n',
    )
    moved = max(abs(c['gt_omega_mean'] - c['recorded_mean']) for c in scored) if scored else 0.0
    print(f'{len(scored)} cells scored exactly; the largest move of a cell mean is {moved:.5f}; wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
