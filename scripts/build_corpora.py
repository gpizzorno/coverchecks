#!/usr/bin/env python3
"""Measure every corpus and write `runs/corpora.json` and `runs/planted_graphs.json`.

python scripts/build_corpora.py

"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from coverchecks.report.sources import (
    measure_corpora,
    measure_corpus_weights,
    measure_planted_graphs,
    measure_reference_graphs,
)


def main() -> int:
    """Measure the corpora and write the index."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/corpora.json'))
    parser.add_argument(
        '--planted-out',
        type=Path,
        default=Path('runs/planted_graphs.json'),
        help='every planted graph from its suite index, the declared source of realized mu',
    )
    args = parser.parse_args()

    planted = measure_planted_graphs(args.data_dir)
    args.planted_out.parent.mkdir(parents=True, exist_ok=True)
    args.planted_out.write_text(json.dumps(planted, separators=(',', ':')) + '\n')
    print(f'Wrote {len(planted)} planted graphs to {args.planted_out}')
    reference = measure_reference_graphs(args.data_dir)
    reference_out = args.planted_out.with_name('reference_graphs.json')
    reference_out.write_text(json.dumps(reference, indent=1) + '\n')
    print(f'Wrote {len(reference)} reference-cover subsamples to {reference_out}')
    weights_out = args.planted_out.with_name('corpus_weights.json')
    weights_out.write_text(json.dumps(measure_corpus_weights(args.data_dir), indent=1) + '\n')
    print(f"Wrote the weighted corpora's strength statistics to {weights_out}")

    corpora = measure_corpora(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([asdict(c) for c in corpora], indent=1) + '\n')

    width = max(len(c.name) for c in corpora)
    for corpus in corpora:
        graphs = f'{corpus.graphs} graphs' if corpus.graphs > 1 else 'single graph'
        print(f'  {corpus.name:<{width}}  {corpus.nodes:>7,} nodes  {corpus.edges:>8,} edges  ({graphs})')
    print(f'\nWrote {len(corpora)} corpora to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
