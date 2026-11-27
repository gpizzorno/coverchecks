#!/usr/bin/env python
"""Aggregate a set of wiki-topcats sweeps into summary and paired-comparison tables.

    python scripts/aggregate.py                       # runs/wtgt_sub0* -> runs/aggregated_gt
    python scripts/aggregate.py --prefix wt_sub --out runs/aggregated

The `wtgt_*` runs carry ground-truth accuracy columns (`gt_f1`, `gt_omega`, `gt_onmi`) that
the `wt_*` runs do not. `aggregate_runs` picks up whatever is present and warns about the rest,
so one script serves both.
"""

import argparse
from pathlib import Path

from coverchecks.cluster import aggregate_runs, paired_dlpa_comparison

PAIRED_METRICS = (
    'ov_modularity_mean', 'dq_modularity_mean', 'lq_modularity_mean',
    'omega_mean', 'onmi_mean',
    # accuracy, present only in runs that had a ground truth
    'gt_f1_mean', 'gt_omega_mean', 'gt_onmi_mean',
)


def main() -> int:
    """Aggregate the sweeps and write the summary and paired DLPA tables."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prefix', default='wtgt_sub', help='run-directory prefix under runs/')
    parser.add_argument('--n', type=int, default=5, help='number of subsamples')
    parser.add_argument('--out', default=None, help='output directory (default runs/aggregated[_gt])')
    args = parser.parse_args()

    runs = [f'runs/{args.prefix}{i:02d}' for i in range(args.n)]
    missing = [r for r in runs if not (Path(r) / 'results.csv').exists()]
    if missing:
        msg = f'collect these first: {missing}'
        raise SystemExit(msg)

    out = Path(args.out or ('runs/aggregated_gt' if args.prefix.startswith('wtgt') else 'runs/aggregated'))
    out.mkdir(parents=True, exist_ok=True)

    summary = aggregate_runs(runs)
    summary.to_csv(out / 'summary_with_ci.csv', index=False)
    print(f'{len(summary)} parameter combinations x {summary["n_subsamples"].max()} subsamples -> {out}')

    for metric in PAIRED_METRICS:
        try:
            paired = paired_dlpa_comparison(runs, metric=metric)
        except KeyError:
            print(f'  {metric:<22} absent from these runs, skipped')
            continue
        paired.to_csv(out / f'dlpa_paired_{metric}.csv', index=False)
        n_sig = int(paired['significant'].sum())
        print(f'  {metric:<22} {n_sig:>3}/{len(paired)} settings with a significant DLPA effect')

    best = summary.sort_values('ov_modularity_mean_mean', ascending=False).head(10)
    cols = ['threshold', 'max_iterations', 'min_community_size', 'use_dlpa_weights',
            'ov_modularity_mean_mean', 'ov_modularity_mean_ci', 'omega_mean_mean',
            'gt_f1_mean_mean', 'gt_omega_mean_mean']
    print('\nTop 10 by mean Q_ov across subsamples:')
    print(best[[c for c in cols if c in best.columns]].round(4).to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
