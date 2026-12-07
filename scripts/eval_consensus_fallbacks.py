#!/usr/bin/env python3
"""Compare the consensus closing rules on the retained final ensembles.

python scripts/eval_consensus_fallbacks.py --out runs/consensus_fallbacks.json

"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from coverchecks.consensus import fallback_cover
from coverchecks.datasets import load_dataset
from coverchecks.metrics.cluster_stats import cover_shape
from coverchecks.metrics.omega_index import omega_index

RULES = ('representative', 'first', 'random')

# the report fields carried onto every stream row, verbatim
REPORT_FIELDS = (
    'tau',
    'n_runs',
    'converged',
    'iterations',
    'distinct_covers_per_iteration',
    'block_diagonality_per_iteration',
)


def final_ensemble(cell_dir: Path, restore: dict[str, Any]) -> tuple[dict[str, Any], list[dict[Any, list[Any]]]]:
    """Read one cell's convergence report and the final examined ensemble it retained.

    Arguments:
        cell_dir: `<stream>/iterations/<combination_id>_seed<n>/`.
        restore: the graph's nodes keyed by their text.

    Returns:
        The report, and one cover per retained run of the final ensemble.

    Raises:
        KeyError: if a stored node id points to no node of the graph.
        ValueError: if the retention is incomplete.

    """
    report = json.loads((cell_dir / 'report.json').read_text())
    final = len(report['distinct_covers_per_iteration'])
    paths = sorted(cell_dir.glob(f'iter{final}_run*.json.gz'))
    if len(paths) != report['n_runs']:
        msg = f'{cell_dir} retains {len(paths)} covers of ensemble {final}, expected {report["n_runs"]}'
        raise ValueError(msg)
    covers = []
    for path in paths:
        raw = json.loads(gzip.decompress(path.read_bytes()))['cover']
        covers.append({cid: [restore[str(node)] for node in members] for cid, members in raw.items()})
    return report, covers


def main() -> int:
    """Run the comparison over every retained stream and write one JSON record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument(
        '--prefix',
        default='advogato_undir_c17_',
        help='the retained sweep. Its streams are <prefix>consensus_tau*_s*',
    )
    parser.add_argument('--out', type=Path, default=Path('runs/consensus_fallbacks.json'))
    args = parser.parse_args()

    run_dirs = sorted(args.runs_dir.glob(f'{args.prefix}consensus_tau*_s*'))
    if not run_dirs:
        msg = f'no stream directories match {args.prefix}consensus_tau*_s* under {args.runs_dir}/'
        raise SystemExit(msg)

    manifests = [json.loads((d / 'manifest.json').read_text()) for d in run_dirs]
    datasets = {(m['dataset'], json.dumps(m['dataset_options'], sort_keys=True)) for m in manifests}
    if len(datasets) != 1:
        msg = f'streams disagree about their dataset: {sorted(datasets)}'
        raise SystemExit(msg)
    name, options = manifests[0]['dataset'], manifests[0]['dataset_options']
    graph = load_dataset(name, args.data_dir, options)
    nodes = list(graph.nodes())
    restore = {str(node): node for node in nodes}
    if len(restore) != len(nodes):
        msg = "two of the graph's nodes print alike, so a stored id cannot be restored"
        raise SystemExit(msg)

    stream_rows: list[dict[str, Any]] = []
    returned: dict[tuple[float, int, str], list[tuple[dict[Any, list[Any]], float]]] = defaultdict(list)
    for run_dir in run_dirs:
        stream = int(re.search(r'_s(\d+)$', run_dir.name).group(1))  # ty: ignore[missing-union-attribute]
        for cell_dir in sorted((run_dir / 'iterations').iterdir()):
            if not (cell_dir / 'report.json').exists():
                continue
            report, covers = final_ensemble(cell_dir, restore)
            row: dict[str, Any] = {'stream': stream, **{key: report[key] for key in REPORT_FIELDS}}
            for rule in RULES:
                cover = fallback_cover(covers, rule, seed=1000 * stream + report['n_runs'])
                shape = cover_shape(cover)
                covered = {node for members in cover.values() for node in members}
                row[f'{rule}_k'] = shape['n_communities']
                row[f'{rule}_overlap_pct'] = shape['overlap_pct']
                row[f'{rule}_coverage_pct'] = 100 * len(covered) / len(nodes)
                returned[(report['tau'], report['n_runs'], rule)].append((cover, shape['overlap_pct']))
            stream_rows.append(row)
            print(
                f'tau={report["tau"]} n_runs={report["n_runs"]:>3} s{stream}: '
                f'converged={report["converged"]} '
                f'distinct={report["distinct_covers_per_iteration"][-1]:>3} '
                + ' '.join(f'{rule}={row[f"{rule}_overlap_pct"]:.2f}%' for rule in RULES),
                flush=True,
            )

    cell_rows = []
    for (tau, n_runs, rule), entries in sorted(returned.items()):
        covers = [cover for cover, _ in entries]
        omegas = [
            omega_index(first, second, nodes=nodes) for i, first in enumerate(covers) for second in covers[i + 1 :]
        ]
        cell_rows.append(
            {
                'tau': tau,
                'n_runs': n_runs,
                'rule': rule,
                'streams': len(covers),
                'omega_mean': fmean(omegas),
                'omega_min': min(omegas),
                'omega_max': max(omegas),
                'overlap_pct_mean': fmean(share for _, share in entries),
            },
        )

    converged = sum(1 for row in stream_rows if row['converged'])
    record = {
        'dataset': name,
        'dataset_options': options,
        'prefix': args.prefix,
        'random_seed_rule': '1000 * stream + n_runs',
        'cells_total': len(stream_rows),
        'unanimity_met': converged,
        'cells': cell_rows,
        'streams': stream_rows,
    }
    args.out.write_text(json.dumps(record, indent=1))
    print(f'\nunanimity met in {converged} of {len(stream_rows)} stream-cells')
    print(f'wrote {len(cell_rows)} cell rows and {len(stream_rows)} stream rows to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
