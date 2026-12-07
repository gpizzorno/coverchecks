#!/usr/bin/env python3
"""Score OSLOM with the weights (`-w`) against OSLOM without them (`-uw`) on the weighted suite.

python scripts/eval_weighted_oslom.py [--workers 8] [--out runs/wlfr_oslom.json]

"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from coverchecks.benchmarks import load_lfr
from coverchecks.methods.oslom import oslom
from coverchecks.metrics.cluster_stats import cover_shape
from coverchecks.scoring import _score_against_reference

# both of OSLOM's exposed parameters are nearly inert on the unweighted suite: `-t` varies gt_Ω
# by 2% over a 4x range and `-cp` by 0.3% over a 9x range
THRESHOLDS = (0.05, 0.1, 0.2)
COVERAGES = (0.1, 0.5, 0.9)
SEEDS = (42, 43, 44, 45, 46)


def _graphs(data_dir: Path) -> list[Path]:
    return sorted(data_dir.glob('wlfr_*.json.gz'))


def _one(path: str, arm: str, threshold: float, coverage: float, seed: int) -> dict:
    """Score a single (graph, arm, setting, seed) cell."""
    benchmark = load_lfr(Path(path))
    started = time.time()
    communities = oslom(
        benchmark.graph,
        weight='weight' if arm == 'weighted' else None,
        threshold=threshold,
        coverage=coverage,
        seed=seed,
    )
    # score against the full node set
    scored = _score_against_reference(
        communities,
        benchmark.ground_truth,
        sorted(benchmark.graph.nodes()),
    )
    # the detected overlap is recorded beside the accuracy
    shape = cover_shape(communities)
    stem = Path(path).name.removesuffix('.json.gz')
    return {
        'stem': stem,
        'mu': int(stem.split('_')[1].removeprefix('mu')) / 100,
        'on': int(stem.split('_')[2].removeprefix('on')),
        'arm': arm,
        'threshold': threshold,
        'coverage': coverage,
        'seed': seed,
        'k': len(communities),
        'gt_k': len(benchmark.ground_truth),
        'gt_f1': scored['f1'],
        'gt_omega': scored['omega'],
        'gt_onmi': scored['onmi'],
        'overlap_pct': shape['overlap_pct'],
        'memberships_per_node': shape['memberships_per_node'],
        'planted_overlap_pct': 100.0 * int(stem.split('_')[2].removeprefix('on')) / benchmark.graph.number_of_nodes(),
        'seconds': time.time() - started,
    }


def main() -> int:
    """Run every cell of the paired design and write the raw per-cell records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data/lfr-benchmarks')
    parser.add_argument('--out', default='runs/wlfr_oslom.json')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    paths = _graphs(Path(args.data_dir))
    if not paths:
        print(
            f'no wlfr_*.json.gz in {args.data_dir}—build with python scripts/build_lfr.py --weighted --prefix wlfr',
        )
        return 1

    cells = [
        (str(path), arm, threshold, coverage, seed)
        for path in paths
        for arm in ('unweighted', 'weighted')
        for threshold in THRESHOLDS
        for coverage in COVERAGES
        for seed in SEEDS
    ]
    print(
        f'{len(paths)} graphs x 2 arms x {len(THRESHOLDS)} thresholds x '
        f'{len(COVERAGES)} coverages x {len(SEEDS)} seeds = {len(cells)} OSLOM calls',
    )

    rows, started = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_one, *cell): cell for cell in cells}
        for done, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if done % 50 == 0 or done == len(cells):
                rate = (time.time() - started) / done
                print(
                    f'  {done}/{len(cells)}  {rate:.2f}s/call elapsed-equivalent, '
                    f'~{rate * (len(cells) - done) / 60:.1f} min left',
                    flush=True,
                )
            # written as each graph finishes
            if done % 100 == 0:
                Path(args.out).write_text(json.dumps(rows, indent=1))

    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f'\nWrote {len(rows)} rows to {args.out} in {(time.time() - started) / 60:.1f} min')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
