#!/usr/bin/env python3
"""Extract the edge-weight multisets of the real corpora, for planted suites with realistic weights.

python scripts/build_weight_samples.py                 # every corpus below
python scripts/build_weight_samples.py --corpus advogato

"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from coverchecks.benchmarks.weight_samples import digest, load_weight_sample
from coverchecks.datasets import load_dataset

OUT_DIR = Path('data/weight-samples')

# name -> (dataset, loader options). Enron's options match the diagnostics presets
CORPORA: dict[str, tuple[str, dict[str, Any]]] = {
    'enron-internal': ('enron', {'internal_only': True, 'min_weight': 1}),
    'enron-full': ('enron', {'internal_only': False, 'min_weight': 1}),
    'advogato': ('advogato', {}),
}


def build(name: str, data_dir: Path) -> Path:
    """Extract one corpus's weights and write the sample."""
    dataset, options = CORPORA[name]
    graph = load_dataset(dataset, data_dir, options)
    values = sorted(float(d['weight']) for _, _, d in graph.edges(data=True) if 'weight' in d)
    if not values:
        msg = f'{name}: the loaded graph carries no weights'
        raise ValueError(msg)
    path = data_dir / 'weight-samples' / f'{name}.json.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'name': name,
        'dataset': dataset,
        'options': options,
        'n': len(values),
        'distinct': len(set(values)),
        'sha256': digest(values),
        'values': values,
    }
    with path.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        handle.write(json.dumps(payload).encode('utf-8'))
    return path


def main() -> int:
    """Build the requested samples and report their size and spread."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--corpus', choices=sorted(CORPORA), nargs='*', default=sorted(CORPORA))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    args = parser.parse_args()
    for name in args.corpus:
        path = build(name, args.data_dir)
        values = load_weight_sample(name, args.data_dir)
        print(
            f'{name:<15} n={len(values):>7}  distinct={len(set(values)):>5}  '
            f'min={values[0]:g}  median={values[len(values) // 2]:g}  max={values[-1]:g}  -> {path}',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
