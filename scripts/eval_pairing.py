#!/usr/bin/env python3
"""Measure the gain from pairing in a comparison of two configurations, on the wiki-topcats subsamples.

python scripts/eval_pairing.py --out runs/pairing_gain.json

"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from typing import Any, cast

import numpy as np
from scipy import stats

from coverchecks.cluster.aggregate import aggregate_runs, compare_dlpa, paired_dlpa_comparison

# the key used to identify a run directory's parameter grid
KEYS = ['threshold', 'max_iterations', 'min_community_size', 'max_community_size', 'target_size_range']

# largest tolerable disagreement between the paired and unpaired point estimates
POINT_ESTIMATE_TOLERANCE = 1e-9

# metrics used to check the resolved settings
REPLICATION_METRICS = ('dq_modularity_mean', 'lq_modularity_mean', 'omega_mean', 'gt_omega_mean', 'gt_onmi_mean')
FAMILY_ALPHA = 0.05


def _p_value(delta: float, sem: float, n_pairs: int) -> float:
    """Return the two-sided t-test p-value of a paired mean difference, df = n_pairs - 1 (the interval's own test)."""
    return float(2 * stats.t.sf(abs(delta / sem), n_pairs - 1))


def _corrected(p_values: list[float], alpha: float = FAMILY_ALPHA) -> dict[str, int]:
    """Count the p-values that survive Holm's and Benjamini and Hochberg's corrections at `alpha`."""
    order = sorted(p_values)
    count = len(order)
    holm = 0
    for rank, value in enumerate(order):
        if value > alpha / (count - rank):
            break
        holm += 1
    bh = max((rank for rank, value in enumerate(order, 1) if value <= alpha * rank / count), default=0)
    return {'holm': holm, 'benjamini_hochberg': bh}


def robustness(directories: list[Path], metric: str, resolved_keys: list[tuple]) -> dict:
    """Check whether the resolved settings replicate under other metrics and with a subsample held out."""
    base = paired_dlpa_comparison(directories, metric=metric).set_index(KEYS)
    signs = {key: np.sign(base.loc[key, 'delta_mean']) for key in resolved_keys}
    metrics = {}
    for other in REPLICATION_METRICS:
        try:
            frame = paired_dlpa_comparison(directories, metric=other).set_index(KEYS)
        except KeyError:
            continue
        metrics[other] = {
            'resolved_overall': int(frame['significant'].sum()),
            'resolved_of_these': int(sum(bool(frame.loc[key, 'significant']) for key in resolved_keys)),
            'same_sign_of_these': int(
                sum(np.sign(frame.loc[key, 'delta_mean']) == signs[key] for key in resolved_keys),
            ),
        }
    held_out = []
    for index, left_out in enumerate(directories):
        frame = paired_dlpa_comparison([d for i, d in enumerate(directories) if i != index], metric=metric)
        frame = frame.set_index(KEYS)
        held_out.append(
            {
                'held_out': left_out.name,
                'resolved_of_these': int(sum(bool(frame.loc[key, 'significant']) for key in resolved_keys)),
                'same_sign_of_these': int(
                    sum(np.sign(frame.loc[key, 'delta_mean']) == signs[key] for key in resolved_keys),
                ),
            },
        )
    return {'metrics': metrics, 'held_out': held_out}


def main() -> int:
    """Compare paired and unpaired intervals over one shared parameter grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-glob', default='runs/wtc_sub*')
    parser.add_argument('--metric', default='ov_modularity_mean')
    parser.add_argument('--out', type=Path, default=Path('runs/pairing_gain.json'))
    args = parser.parse_args()

    directories = sorted(Path().glob(args.run_glob))
    if not directories:
        msg = f'no run directories match {args.run_glob}'
        raise FileNotFoundError(msg)

    paired = paired_dlpa_comparison(directories, metric=args.metric).set_index(KEYS)
    unpaired = compare_dlpa(aggregate_runs(directories), metric=args.metric).set_index(KEYS)
    # the interval on a difference of two means treated as independent
    widths = (unpaired[f'{args.metric}_ci_standard'] ** 2 + unpaired[f'{args.metric}_ci_dlpa'] ** 2) ** 0.5
    joined = paired.join(widths.rename('unpaired_ci'), how='inner').join(
        unpaired[['delta']].rename(columns={'delta': 'unpaired_delta'}),
        how='inner',
    )

    drift = (joined['delta_mean'] - joined['unpaired_delta']).abs().max()
    if drift > POINT_ESTIMATE_TOLERANCE:
        msg = (
            f'paired and unpaired point estimates differ by {drift:.3e}, which they cannot do '
            'on a balanced design. The two comparisons are not reading the same runs.'
        )
        raise ValueError(msg)

    rows = [
        {
            'delta': float(row.delta_mean),
            'paired_ci': float(row.delta_ci),
            'unpaired_ci': float(row.unpaired_ci),
            'n_pairs': int(row.n_pairs),
            'p': _p_value(float(row.delta_mean), float(row.delta_sem), int(row.n_pairs)),
        }
        for row in cast('Iterable[Any]', joined.itertuples())
    ]
    resolved_keys = [
        index for index, row in zip(joined.index, rows, strict=True) if abs(row['delta']) > row['paired_ci']
    ]
    payload = {
        'corpus': 'wiki-topcats subsamples',
        'metric': args.metric,
        'n_subsamples': len(directories),
        'n_settings': len(rows),
        'paired_ci_median': median(r['paired_ci'] for r in rows),
        'unpaired_ci_median': median(r['unpaired_ci'] for r in rows),
        'resolved_paired': sum(abs(r['delta']) > r['paired_ci'] for r in rows),
        'resolved_unpaired': sum(abs(r['delta']) > r['unpaired_ci'] for r in rows),
        # the number of resolved settings a multiple-comparison correction keeps, the number a family of this size
        # produces by chance, and whether they replicate
        'expected_by_chance': FAMILY_ALPHA * len(rows),
        'min_p': min(r['p'] for r in rows),
        'corrected': _corrected([r['p'] for r in rows]),
        'robustness': robustness(directories, args.metric, resolved_keys),
        'settings': rows,
    }
    args.out.write_text(json.dumps(payload, indent=1))

    print(f'{payload["n_settings"]} settings over {payload["n_subsamples"]} subsamples')
    print(
        f'  paired   median half-width {payload["paired_ci_median"]:.4f} '
        f'-> {payload["resolved_paired"]} settings resolved',
    )
    print(
        f'  unpaired median half-width {payload["unpaired_ci_median"]:.4f} '
        f'-> {payload["resolved_unpaired"]} settings resolved',
    )
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
