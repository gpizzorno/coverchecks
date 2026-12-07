#!/usr/bin/env python3
"""Score SLPA without its size-shaping stage beside cdlib's SLPA, on the wiki-topcats subsamples.

python scripts/validate_slpa_cdlib.py          # runs/slpa_cdlib.json

"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUBSAMPLES = tuple(f'sub0{i}' for i in range(5))
THRESHOLDS = (0.1, 0.2, 0.3)
SEEDS = (42, 43, 44)
ITERATIONS = 20
# the size-shaping stage off
UNSHAPED = {'min_community_size': None, 'max_community_size': None, 'target_size_range': None}


def _subsample(name: str) -> list[dict[str, Any]]:
    import cdlib  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from cdlib import algorithms  # noqa: PLC0415

    from coverchecks import datasets  # noqa: PLC0415
    from coverchecks.cluster.methods import run_parameter_set  # noqa: PLC0415
    from coverchecks.scoring import _score_against_reference  # noqa: PLC0415

    dataset = f'wikitopcats:{name}'
    graph = datasets.load_dataset(dataset, ROOT / 'data')
    truth = datasets.load_ground_truth(dataset, ROOT / 'data')
    assert truth is not None
    nodes = sorted(graph.nodes())
    projection = graph.to_undirected()
    rows = []
    for threshold in THRESHOLDS:
        for arm, view in (('directed', graph), ('projection', projection)):
            row = run_parameter_set(
                view,
                {
                    'threshold': threshold,
                    'max_iterations': ITERATIONS,
                    'use_dlpa_weights': False,
                    **UNSHAPED,
                    'graph_label': name,
                },
                'slpa',
                n_seeds=len(SEEDS),
                random_seed_base=SEEDS[0],
                stability_metrics=(),
                ground_truth=truth,
            )
            rows.append(
                {
                    'subsample': name,
                    'arm': arm,
                    'threshold': threshold,
                    'seeds': len(SEEDS),
                    'gt_omega': row['gt_omega_mean'],
                    'gt_f1': row['gt_f1_mean'],
                    'gt_onmi': row['gt_onmi_mean'],
                    'communities': row['detected_n_communities'],
                },
            )
        scores, counts = [], []
        for seed in SEEDS:
            np.random.seed(seed)  # cdlib's SLPA draws from numpy's global generator
            cover = algorithms.slpa(projection, t=ITERATIONS + 1, r=threshold).communities
            scores.append(_score_against_reference(dict(enumerate(cover)), truth, nodes))
            counts.append(len(cover))
        rows.append(
            {
                'subsample': name,
                'arm': 'cdlib',
                'threshold': threshold,
                'seeds': len(SEEDS),
                'gt_omega': fmean(s['omega'] for s in scores),
                'gt_f1': fmean(s['f1'] for s in scores),
                'gt_onmi': fmean(s['onmi'] for s in scores),
                'communities': fmean(counts),
                'cdlib': cdlib.__version__,
            },
        )
    return rows


def main() -> int:
    """Run the three arms on every subsample and write one row per subsample, arm, and threshold."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'slpa_cdlib.json')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for part in pool.map(_subsample, SUBSAMPLES) for row in part]
    [version] = {row['cdlib'] for row in rows if row['arm'] == 'cdlib'}
    args.out.write_text(
        json.dumps(
            {
                'cdlib': version,
                'subsamples': SUBSAMPLES,
                'thresholds': THRESHOLDS,
                'seeds': SEEDS,
                'iterations': ITERATIONS,
                'rows': rows,
            },
            indent=1,
        )
        + '\n',
    )
    print(f'{len(rows)} rows (cdlib {version}) -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
