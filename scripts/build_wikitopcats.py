#!/usr/bin/env python
"""Build and save wiki-topcats benchmark subsamples.

    python scripts/build_wikitopcats.py --data-dir data --n 5
    python scripts/build_wikitopcats.py --data-dir data --n 5 --extend 20   # and 20 further subsamples

The draw is sequential: each subsample's categories are unavailable to the later ones. `--extend` continues the same
draw past the first `n`, so the first `n` are the ones `--n` alone builds and the rest are disjoint from them in
categories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coverchecks.benchmarks import build_subsamples
from coverchecks.datasets import SUBSAMPLE_DIR


def main() -> int:
    """Build subsamples and write them under <data-dir>/wiki-topcats-subsamples/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='data', help='root data directory')
    parser.add_argument('--n', type=int, default=5, help='number of independent subsamples')
    parser.add_argument('--target-nodes', type=int, default=8000)
    parser.add_argument('--max-categories', type=int, default=60)
    parser.add_argument('--min-shared', type=int, default=10, help='snowball tightness')
    parser.add_argument('--min-category-size', type=int, default=50)
    parser.add_argument('--max-category-size', type=int, default=400)
    parser.add_argument('--min-categories', type=int, default=20, help='reject smaller subsamples')
    parser.add_argument('--min-nodes', type=int, default=1000, help='reject smaller subsamples')
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--prefix', default='sub', help='output file stem prefix')
    parser.add_argument('--extend', type=int, default=0, help='further subsamples drawn after the first n')
    parser.add_argument('--extend-prefix', default='ext', help='file stem prefix of the further subsamples')
    args = parser.parse_args()
    if args.extend and args.extend_prefix == args.prefix:
        parser.error('--extend-prefix must differ from --prefix')

    source = Path(args.data_dir) / 'wiki-topcats'
    out_dir = Path(args.data_dir) / SUBSAMPLE_DIR

    print(f'Building {args.n} subsample(s) and {args.extend} further from {source} ...')
    subsamples = build_subsamples(
        source,
        n_subsamples=args.n + args.extend,
        min_category_size=args.min_category_size,
        max_category_size=args.max_category_size,
        min_shared=args.min_shared,
        max_categories=args.max_categories,
        target_nodes=args.target_nodes,
        min_categories=args.min_categories,
        min_nodes=args.min_nodes,
        random_seed=args.random_seed,
    )

    _save(subsamples[: args.n], out_dir, args.prefix, 'index.json')
    if args.extend:
        _save(subsamples[args.n :], out_dir, args.extend_prefix, f'{args.extend_prefix}_index.json')
    return 0


def _save(subsamples: list, out_dir: Path, prefix: str, index_name: str) -> None:
    """Save subsamples as `<prefix>00.json.gz`, ... with their statistics in `index_name`."""
    summary = []
    for index, subsample in enumerate(subsamples):
        stem = f'{prefix}{index:02d}'
        path = subsample.save(out_dir / f'{stem}.json.gz')
        stats = subsample.stats()
        stats['stem'] = stem
        stats['dataset'] = f'wikitopcats:{stem}'
        summary.append(stats)
        print(
            f'  {stem}  {stats["n_nodes"]:>6} nodes  {stats["n_edges"]:>7} edges  '
            f'{stats["n_communities"]:>3} comms  {stats["overlap_pct"]:>5.1f}% overlap  '
            f'{path.stat().st_size / 1e6:.1f} MB  [{stats["seed_category"]}]',
        )

    index_path = out_dir / index_name
    with index_path.open('w') as handle:
        json.dump(summary, handle, indent=2)
    print(f'\nWrote {len(subsamples)} subsample(s) and {index_path}')


if __name__ == '__main__':
    raise SystemExit(main())
