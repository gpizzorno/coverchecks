#!/usr/bin/env python3
"""Run OSLOM on the Enron graph used by Mall et al. (2014), counting communities at every level.

python scripts/eval_mall_enron.py --out runs/mall_enron_r10h50.json
python scripts/eval_mall_enron.py --oslom-runs 3 --out runs/mall_enron_r3h3.json

"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import describe_cover, oslom_depth, save_cover
from coverchecks.methods.oslom import binary_for, oslom_levels

SEEDS = tuple(range(42, 52))


def measure_seed(  # noqa: PLR0913
    graph: Any,
    seed: int,
    *,
    runs: int | None,
    higher_runs: int | None,
    timeout: int,
    covers_dir: Path | None,
) -> dict[str, Any]:
    """Run OSLOM once and describe every level it wrote."""
    depth: dict[str, Any] = oslom_depth(runs, higher_runs)
    started = time.time()
    levels = oslom_levels(graph, weight=None, threshold=0.1, coverage=0.5, seed=seed, timeout=timeout, **depth)
    seconds = time.time() - started
    if covers_dir is not None:
        for level, cover in enumerate(levels):
            save_cover(
                covers_dir,
                cover,
                graph='email-enron-snap',
                method='oslom',
                arm=f'level{level}',
                threshold=0.1,
                seed=seed,
                **depth,
            )
    return {
        'seed': seed,
        'seconds': round(seconds, 1),
        'levels': [{'level': level, **describe_cover(graph, cover)} for level, cover in enumerate(levels)],
    }


def summarise(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return, per level, the range of community counts over seeds, the figure reported by Mall et al."""
    by_level: dict[int, list[int]] = {}
    for record in records:
        for level in record['levels']:
            by_level.setdefault(level['level'], []).append(level['k'])
    return [
        {'level': level, 'seeds': len(ks), 'k_min': min(ks), 'k_max': max(ks), 'k_mean': round(sum(ks) / len(ks), 1)}
        for level, ks in sorted(by_level.items())
    ]


def main() -> int:
    """Run every seed not already recorded and write the per-seed levels and their summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset', default='email-enron-snap')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument(
        '--oslom-runs',
        type=int,
        default=None,
        help="OSLOM -r (and -hr unless given). Omit for OSLOM's own 10/50",
    )
    parser.add_argument('--oslom-higher-runs', type=int, default=None)
    parser.add_argument('--timeout', type=int, default=86400, help='per OSLOM call, seconds')
    parser.add_argument(
        '--keep-covers',
        action='store_true',
        help="write every level's cover at every seed to <out stem>_covers/",
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.oslom_higher_runs is not None and args.oslom_runs is None:
        parser.error('--oslom-higher-runs needs --oslom-runs, so the depth is stated in full')

    graph = load_dataset(args.dataset, args.data_dir, {})
    depth = oslom_depth(args.oslom_runs, args.oslom_higher_runs)
    binary = binary_for(graph).name
    print(
        f'{args.dataset}: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} arcs; '
        f'{binary} -uw at {depth.get("runs", 10)}/{depth.get("higher_runs", 50)}',
        flush=True,
    )

    payload: dict[str, Any] = (
        json.loads(args.out.read_text())
        if args.out.exists()
        else {
            'dataset': args.dataset,
            'n_nodes': graph.number_of_nodes(),
            'n_arcs': graph.number_of_edges(),
            'depth': depth or {'runs': 10, 'higher_runs': 50},
            'threshold': 0.1,
            'coverage': 0.5,
            'oslom_binary': binary,
            'records': [],
        }
    )
    # a file without the key was written with oslom_dir
    if payload.get('oslom_binary', 'oslom_dir') != binary:
        parser.error(
            f'{args.out} was written with {payload.get("oslom_binary", "oslom_dir")}, and this '
            f'run uses {binary}. Write it to a new --out',
        )
    done = {record['seed'] for record in payload['records']}
    covers_dir = args.out.with_name(f'{args.out.stem}_covers') if args.keep_covers else None
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        if seed in done:
            print(f'  seed {seed}: already recorded', flush=True)
            continue
        record = measure_seed(
            graph,
            seed,
            runs=args.oslom_runs,
            higher_runs=args.oslom_higher_runs,
            timeout=args.timeout,
            covers_dir=covers_dir,
        )
        payload['records'].append(record)
        payload['summary'] = summarise(payload['records'])
        payload['complete'] = {r['seed'] for r in payload['records']} >= set(args.seeds)
        args.out.write_text(json.dumps(payload, indent=1) + '\n')
        ks = ', '.join(str(level['k']) for level in record['levels'])
        print(f'  seed {seed}: {len(record["levels"])} levels, k = {ks}  ({record["seconds"]:.0f}s)', flush=True)

    for row in payload.get('summary', []):
        print(f'  level {row["level"]}: k {row["k_min"]}-{row["k_max"]} over {row["seeds"]} seeds')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
