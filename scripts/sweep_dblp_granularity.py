#!/usr/bin/env python3
"""Sweep DBLP subsample granularity and test the null-term damping mechanism.

    python scripts/sweep_dblp_granularity.py --out runs/dblp_granularity.json

Measured anchors, for orientation:

    LFR lfr_mu30_on0_om2 (k=21, n=1000)   null ratio 0.0035
    DBLP dblp_k60_seed920 (k=60, n=10924) null ratio 0.0000299

"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

from coverchecks.benchmarks.dblp import build_subsamples, collapse_to_partition, load_subsample

# community counts to snowball to
DEFAULT_TARGETS = (5, 10, 20, 40, 60, 100, 150)
DEFAULT_SEEDS_PER_TARGET = 3


def _validator() -> Any:
    """Load the sibling validation script as a module, to reuse its ladders unchanged."""
    spec = importlib.util.spec_from_file_location('qv', Path(__file__).parent / 'validate_quality_measures.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# fields of a recorded record that identify the *graph* it was computed on
GRAPH_IDENTITY = ('n_nodes', 'n_edges', 'true_k', 'max_communities', 'overlap_pct')


def recompute_nulls(records: list[dict[str, Any]], subsample_dir: Path, qv: Any) -> int:
    """Replace each record's `nulls` block in place, leaving every other field alone.

    Arguments:
        records: the recorded sweep, modified in place.
        subsample_dir: the directory holding the rebuilt subsamples.
        qv: the loaded validation module.

    Returns:
        The number of records refused.

    """
    by_stem = {record['stem']: record for record in records}
    refused = 0
    for path in sorted(subsample_dir.glob('dblp_k*_seed*.json.gz')):
        stem = path.stem.removesuffix('.json')
        record = by_stem.pop(stem, None)
        if record is None:
            print(f'  skipped  {stem} (not in the recorded sweep)')
            continue
        sample = load_subsample(path)
        stats = sample.stats()
        rebuilt = {
            'n_nodes': sample.graph.number_of_nodes(),
            'n_edges': stats['n_edges'],
            'true_k': len(sample.ground_truth),
            'max_communities': sample.params.get('max_communities'),
            'overlap_pct': stats['overlap_pct'],
        }
        if any(record.get(field) != rebuilt[field] for field in GRAPH_IDENTITY):
            differs = [f for f in GRAPH_IDENTITY if record.get(f) != rebuilt[f]]
            print(f'  refused  {stem}—rebuilt graph differs in {", ".join(differs)}')
            refused += 1
            continue
        was = record['nulls']['null_ratio']
        record['nulls'] = qv.null_terms(sample.graph, sample.ground_truth)
        now = record['nulls']['null_ratio']
        print(f'  {stem:<28} null_ratio {was:.3e} -> {now:.3e}  ({now / was:.2f}x)')
    for stem in by_stem:
        print(f'  missing   {stem}—no rebuilt subsample, left unchanged')
        refused += 1
    return refused


def main() -> int:
    """Build subsamples across the granularity range, run the ladders, write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--subsample-dir', type=Path, default=Path('data/dblp-subsamples'))
    parser.add_argument('--targets', type=int, nargs='+', default=list(DEFAULT_TARGETS))
    parser.add_argument('--seeds-per-target', type=int, default=DEFAULT_SEEDS_PER_TARGET)
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--skip-build', action='store_true', help='reuse subsamples already in --subsample-dir')
    parser.add_argument(
        '--nulls-only',
        action='store_true',
        help='recompute only the null terms of an existing --out, leaving the '
        'ladders and scores untouched. Refuses any record with a graph that does '
        'not rebuild identically',
    )
    parser.add_argument(
        '--reference',
        choices=('overlapping', 'partition'),
        default='overlapping',
        help='partition: collapse each venue reference to a partition on the same '
        'graph before the ladders run, so directed modularity and '
        'LinkRank are scored only where they are defined',
    )
    parser.add_argument('--out', type=Path, default=Path('runs/dblp_granularity.json'))
    args = parser.parse_args()

    if args.subsample_dir == Path('data/dblp-subsamples') and not args.skip_build:
        # `data/dblp-subsamples` holds the k60 control suite
        msg = (
            'refusing to build into data/dblp-subsamples, which holds the k60 control suite. '
            'Pass a scratch --subsample-dir, or --skip-build to reuse the subsamples already there'
        )
        raise SystemExit(msg)

    if not args.skip_build:
        for target in args.targets:
            print(f'\nBuilding {args.seeds_per_target} subsamples at max_communities={target}')
            build_subsamples(
                args.data_dir,
                args.subsample_dir,
                n=args.seeds_per_target,
                random_seed=args.random_seed,
                max_communities=target,
            )

    qv = _validator()

    if args.nulls_only:
        records = json.loads(args.out.read_text())
        refused = recompute_nulls(records, args.subsample_dir, qv)
        if not refused:
            args.out.write_text(json.dumps(records, indent=1))
            print(f'\nRewrote the null terms of {len(records)} records in {args.out}')
        else:
            print(f'\n {refused} record(s) refused. Nothing written')
        return 1 if refused else 0

    records = []
    for path in sorted(args.subsample_dir.glob('dblp_k*_seed*.json.gz')):
        sample = load_subsample(path)
        if args.reference == 'partition':
            sample = collapse_to_partition(sample)
        record = qv.evaluate(path.stem.removesuffix('.json'), sample.graph, sample.ground_truth)
        if record is None:
            continue
        stats = sample.stats()
        record.update(
            {
                'family': 'dblp',
                'reference': sample.params.get('reference', 'overlapping'),
                'max_communities': sample.params.get('max_communities'),
                'overlap_pct': stats['overlap_pct'],
                'n_edges': stats['n_edges'],
            },
        )
        records.append(record)
        print(
            f'  {path.stem:<28} n={record["n_nodes"]:<6} k={record["true_k"]:<4} '
            f'null_ratio={record["nulls"]["null_ratio"]:.3e}  '
            f'Q_ov={record["truth"]["Q_ov"]:.4f}',
            flush=True,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(records, indent=1))

    qv.summarise(records)

    print(f'\n{"target k":>9}{"n":>8}{"true k":>8}{"null ratio":>13}{"Q_ov peaks?":>13}')
    for r in sorted(records, key=lambda x: (x['max_communities'] or 0, x['n_nodes'])):
        ladder = [row['Q_ov'] for row in r['merge']] + [row['Q_ov'] for row in r['split']]
        peaks = r['truth']['Q_ov'] >= max(ladder, default=float('-inf'))
        print(
            f'{r["max_communities"]:>9}{r["n_nodes"]:>8}{r["true_k"]:>8}'
            f'{r["nulls"]["null_ratio"]:>13.3e}{"YES" if peaks else "no":>13}',
        )

    args.out.write_text(json.dumps(records, indent=1))
    print(f'\nWrote {len(records)} records to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
