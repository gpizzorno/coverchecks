#!/usr/bin/env python3
"""Test whether the consensus re-clustering needs the co-association weights.

python scripts/eval_consensus_weighting.py [--dataset advogato] [--n-runs 8 32] [--taus 0.5 0.7]
[--streams 8] [--workers 8]

"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from analyse_consensus import STREAM_DRAWS, stream_intervals

from coverchecks.cluster.methods import _OslomStreamDetector
from coverchecks.consensus import consensus_cover
from coverchecks.datasets import load_dataset
from coverchecks.metrics.cluster_stats import cover_shape
from coverchecks.metrics.omega_index import omega_index

ARMS = {'weighted': True, 'unweighted': False}
# the sweep's stream settings (configs/consensus/*_undir_consensus_*.yaml)
BASE_RUNS = 3
MAX_ITERATIONS = 3


def seed_base(stream: int) -> int:
    """Return a stream's seed base, as the sweep's configs set it (`random_seed_base`)."""
    return 42 + 1000 * stream


def detector(*, weighted: bool) -> _OslomStreamDetector:
    """Return the sweep's stream detector, reading the co-association weights or not."""
    return _OslomStreamDetector({'weighted': weighted, 'runs': BASE_RUNS, 'oslom_undir': True})


def _key(tau: float, n_runs: int, arm: str) -> str:
    return f'{tau}|{n_runs}|{arm}'


def _restore(cover: dict[str, list[Any]], by_name: dict[str, Any]) -> dict[str, list[Any]]:
    """Map a reloaded cover's members back to the graph's nodes (JSON writes every key as a string)."""
    return {label: [by_name[str(node)] for node in members] for label, members in cover.items()}


def run_stream(
    graph: Any,
    stream: int,
    taus: list[float],
    n_runs: list[int],
    pool: ProcessPoolExecutor,
) -> dict[str, dict[str, Any]]:
    """Run one stream's cells under both arms; return each cell's cover and report, keyed by `_key`."""
    base_seed = seed_base(stream)
    largest = max(n_runs)
    started = time.time()
    base = list(pool.map(detector(weighted=True), [graph] * largest, [base_seed + run for run in range(largest)]))
    print(f'  stream {stream}: {largest} base runs in {time.time() - started:.0f} s', flush=True)
    out = {}
    for tau in taus:
        for n in n_runs:
            for arm, weighted in ARMS.items():
                started = time.time()
                cover, report = consensus_cover(
                    graph,
                    detector(weighted=weighted),
                    n_runs=n,
                    tau=tau,
                    max_iterations=MAX_ITERATIONS,
                    seed_base=base_seed,
                    initial_covers=base[:n],
                    map_fn=pool.map,
                )
                out[_key(tau, n, arm)] = {
                    'cover': {str(k): v for k, v in cover.items()},
                    'converged': bool(report['converged']),
                    'iterations': report['iterations'],
                    'seconds': round(time.time() - started, 1),
                }
                print(
                    f'  stream {stream} tau {tau} n {n} {arm}: k {len(cover)}, '
                    f'converged {report["converged"]}, {time.time() - started:.0f} s',
                    flush=True,
                )
    return out


def paired_difference(
    first: list[list[float]],
    second: list[list[float]],
    draws: int = STREAM_DRAWS,
    seed: int = 42,
) -> dict[str, float]:
    """Interval on mean pairwise agreement of `first` minus `second`, resampling the same streams for both."""
    count = len(first)

    def mean_over(matrix: list[list[float]], indices: list[int]) -> float | None:
        values = [matrix[a][b] for i, a in enumerate(indices) for b in indices[i + 1 :] if a != b]
        return sum(values) / len(values) if values else None

    rng = random.Random(seed)
    replicates = []
    for _ in range(draws):
        indices = [rng.randrange(count) for _ in range(count)]
        a, b = mean_over(first, indices), mean_over(second, indices)
        if a is not None and b is not None:
            replicates.append(a - b)
    replicates.sort()
    everyone = list(range(count))
    return {
        'difference': mean_over(first, everyone) - mean_over(second, everyone),  # ty: ignore[unsupported-operator]
        'low': replicates[int(0.025 * len(replicates))],
        'high': replicates[int(0.975 * len(replicates)) - 1],
        'share_positive': sum(1 for r in replicates if r > 0) / len(replicates),
    }


def score(
    graph: Any,
    streams: dict[int, dict[str, dict[str, Any]]],
    taus: list[float],
    n_runs: list[int],
) -> list[dict[str, Any]]:
    """Score every cell: each arm's cross-stream agreement and shape, and the paired difference."""
    nodes = list(graph.nodes())
    by_name = {str(node): node for node in nodes}
    order = sorted(streams)
    cells = []
    for tau in taus:
        for n in n_runs:
            row: dict[str, Any] = {'tau': tau, 'n_runs': n, 'streams': len(order)}
            matrices = {}
            for arm in ARMS:
                results = [streams[s][_key(tau, n, arm)] for s in order]
                covers = [_restore(r['cover'], by_name) for r in results]
                matrix = [[1.0] * len(covers) for _ in covers]
                for i, first in enumerate(covers):
                    for j in range(i + 1, len(covers)):
                        matrix[i][j] = matrix[j][i] = omega_index(first, covers[j], nodes=nodes)
                shapes = [cover_shape(c) for c in covers]
                placed = [len({node for members in c.values() for node in members}) for c in covers]
                pairs = [matrix[i][j] for i in range(len(covers)) for j in range(i + 1, len(covers))]
                matrices[arm] = matrix
                row[arm] = {
                    'omega': fmean(pairs),
                    **stream_intervals(matrix),
                    'k_mean': fmean(len(c) for c in covers),
                    'overlap_pct': fmean(s['overlap_pct'] for s in shapes),
                    'unassigned_pct': 100 * (1 - fmean(placed) / len(nodes)),
                    'converged': sum(r['converged'] for r in results),
                    'omega_matrix': matrix,
                }
            row['weighted_minus_unweighted'] = paired_difference(matrices['weighted'], matrices['unweighted'])
            cells.append(row)
            diff = row['weighted_minus_unweighted']
            print(
                f'tau {tau} n {n}: weighted {row["weighted"]["omega"]:.4f}, unweighted '
                f'{row["unweighted"]["omega"]:.4f}, difference {diff["difference"]:+.4f} '
                f'[{diff["low"]:+.4f}, {diff["high"]:+.4f}]',
                flush=True,
            )
    return cells


def main() -> int:
    """Run both arms over every stream and cell, resuming from the covers file, and write the scores."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset', default='advogato')
    parser.add_argument('--n-runs', type=int, nargs='+', default=[8, 32])
    parser.add_argument('--taus', type=float, nargs='+', default=[0.5, 0.7])
    parser.add_argument('--streams', type=int, default=8)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    out = args.out or Path('runs') / f'consensus_weighting_{args.dataset}.json'
    checkpoint = out.with_name(out.stem + '_covers.json.gz')

    graph = load_dataset(args.dataset, args.data_dir, {})
    print(f'{args.dataset}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} arcs', flush=True)
    design = {
        'dataset': args.dataset,
        'n_runs': args.n_runs,
        'taus': args.taus,
        'base_runs': BASE_RUNS,
        'max_iterations': MAX_ITERATIONS,
        'binary': 'oslom_undir',
    }
    streams: dict[int, dict[str, dict[str, Any]]] = {}
    if checkpoint.exists():
        with gzip.open(checkpoint, 'rt') as handle:
            saved = json.load(handle)
        if saved['design'] != design:
            msg = f'{checkpoint} holds another design: {saved["design"]}'
            raise SystemExit(msg)
        streams = {int(s): cells for s, cells in saved['streams'].items()}
        print(f'resuming: streams {sorted(streams)} already done', flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stream in range(args.streams):
            if stream in streams:
                continue
            streams[stream] = run_stream(graph, stream, args.taus, args.n_runs, pool)
            with gzip.open(checkpoint, 'wt') as handle:
                json.dump({'design': design, 'streams': streams}, handle)

    cells = score(graph, streams, args.taus, args.n_runs)
    out.write_text(json.dumps({**design, 'streams': args.streams, 'cells': cells}, indent=1))
    print(f'Wrote {len(cells)} cells to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
