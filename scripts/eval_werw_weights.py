#!/usr/bin/env python3
"""Measure the content of the WERW-Kpath weights: their contrast across planted communities, and their tie to degree.

python scripts/eval_werw_weights.py          # runs/werw_weight_signal.json

"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coverchecks.benchmarks.lfr import load_lfr  # noqa: E402
from coverchecks.werw import werw_kpath  # noqa: E402

SUITE = ROOT / 'data' / 'lfr-benchmarks'
SEEDS = (42, 43, 44, 45, 46)
# the study's variants
VARIANTS: dict[str, dict[str, Any]] = {
    'reinforced/both/k20/degree': {'reinforce': True, 'traversal': 'both', 'kappa': 20, 'source': 'degree'},
    'uniform/both/k20/degree': {'reinforce': False, 'traversal': 'both', 'kappa': 20, 'source': 'degree'},
    'reinforced/out/k20/degree': {'reinforce': True, 'traversal': 'out', 'kappa': 20, 'source': 'degree'},
    'reinforced/both/k5/degree': {'reinforce': True, 'traversal': 'both', 'kappa': 5, 'source': 'degree'},
    'reinforced/both/k20/uniform': {'reinforce': True, 'traversal': 'both', 'kappa': 20, 'source': 'uniform'},
}


def _graph(stem: str) -> list[dict[str, Any]]:
    benchmark = load_lfr(SUITE / f'{stem}.json.gz')
    graph = benchmark.graph
    member: dict[Any, set[Any]] = {}
    for label, nodes in benchmark.ground_truth.items():
        for node in nodes:
            member.setdefault(node, set()).add(label)
    degree = dict(graph.degree())
    rows = []
    for variant, settings in VARIANTS.items():
        for seed in SEEDS:
            weights = werw_kpath(graph, seed=seed, **settings)
            inside = [w for (u, v), w in weights.items() if member[u] & member[v]]
            outside = [w for (u, v), w in weights.items() if not member[u] & member[v]]
            values = np.array(list(weights.values()))
            sums = np.array([degree[u] + degree[v] for u, v in weights])
            rows.append(
                {
                    'stem': stem,
                    'mu': float(benchmark.params['mu']),
                    'variant': variant,
                    'seed': seed,
                    'ratio': fmean(inside) / fmean(outside),
                    'degree_correlation': float(np.corrcoef(values, sums)[0, 1]),
                },
            )
    return rows


def main() -> int:
    """Measure every graph, variant, and seed, and write one row each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'werw_weight_signal.json')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    stems = sorted(path.name.removesuffix('.json.gz') for path in SUITE.glob('lfr_mu*_on*_om2.json.gz'))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for part in pool.map(_graph, stems) for row in part]
    args.out.write_text(
        json.dumps({'seeds': SEEDS, 'variants': list(VARIANTS), 'graphs': len(stems), 'rows': rows}, indent=1) + '\n',
    )
    print(f'{len(rows)} rows over {len(stems)} graphs -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
