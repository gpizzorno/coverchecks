#!/usr/bin/env python3
"""Build DBLP co-authorship subsamples, the overlap-only control.

python scripts/build_dblp.py [--n 5] [--out data/dblp-subsamples]

"""

from __future__ import annotations

import argparse
from pathlib import Path

from coverchecks.benchmarks.dblp import build_subsamples, collapse_to_partition, load_subsample


def main() -> int:
    """Draw the subsamples and report the acceptance rate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('data/dblp-subsamples'))
    parser.add_argument('--n', type=int, default=5)
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--min-shared', type=int, default=3)
    parser.add_argument('--max-communities', type=int, default=60)
    parser.add_argument(
        '--partition-from',
        type=Path,
        default=None,
        help='instead of drawing, collapse every subsample in this directory to a '
        'partition reference on the same graph and write it to --out',
    )
    args = parser.parse_args()

    if args.partition_from is not None:
        if args.partition_from.resolve() == args.out.resolve():
            parser.error('--out must differ from --partition-from, or the overlapping originals are overwritten')
        paths = sorted(args.partition_from.glob('dblp_*seed*.json.gz'))
        for path in paths:
            sample = collapse_to_partition(load_subsample(path))
            written = sample.save(args.out / path.name)
            stats = sample.stats()
            print(
                f'  {path.name}: {stats["n_communities"]} communities, {stats["overlap_pct"]}% overlapping -> {written}',
            )
        print(f'\nWrote {len(paths)} partition-reference subsamples to {args.out}.')
        return 0

    print(f'Building {args.n} DBLP subsamples into {args.out}/')
    written = build_subsamples(
        args.data_dir,
        args.out,
        n=args.n,
        random_seed=args.random_seed,
        min_shared=args.min_shared,
        max_communities=args.max_communities,
    )
    print(f'\nWrote {len(written)} subsamples.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
