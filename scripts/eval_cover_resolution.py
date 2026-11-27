#!/usr/bin/env python3
"""Measure how much of each real graph is resolved by the retained cover.

python scripts/eval_cover_resolution.py                  # runs/cover_resolution.json

"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from coverchecks.diagnostics import load_cover, resolution

# retained cover directories
COVER_SETS: dict[str, tuple[str, str]] = {
    f'c3/{stem}_{method}_{arm}_real{"_r3h3" if method == "oslom" else ""}_covers': (corpus, f'c3_{name}.json')
    for stem, name, corpus in (
        ('advogato', 'advogato', 'Advogato'),
        ('enron', 'enron', 'Enron (internal)'),
        ('enron-full', 'enron_full', 'Enron (full)'),
    )
    for method in ('oslom', 'slpa')
    for arm in ('unweighted', 'weighted')
}


def measure(runs: Path) -> list[dict]:
    """Return one row per (corpus, method, arm), per seed and averaged."""
    rows = []
    for directory, (corpus, diagnostics) in COVER_SETS.items():
        if not (runs / directory).exists():
            continue
        n_nodes = {int(row['n_nodes']) for row in json.loads((runs / diagnostics).read_text())}
        if len(n_nodes) != 1:
            msg = f'{diagnostics} disagrees about the node count: {sorted(n_nodes)}'
            raise ValueError(msg)
        [nodes] = n_nodes
        arms: dict[tuple[str, str], list[dict]] = {}
        for path in sorted((runs / directory).glob('*.json')):
            meta = json.loads(path.read_text())
            arms.setdefault((meta['method'], meta['arm']), []).append(
                {'seed': meta['seed'], **resolution(load_cover(path), nodes)},
            )
        for (method, arm), seeds in sorted(arms.items()):
            rows.append(
                {
                    'corpus': corpus,
                    'method': method,
                    'arm': arm,
                    'n_nodes': nodes,
                    'seeds': seeds,
                    **{key: statistics.fmean(s[key] for s in seeds) for key in seeds[0] if key != 'seed'},
                },
            )
    return rows


def main() -> int:
    """Measure every retained real-data cover."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=Path('runs/cover_resolution.json'))
    args = parser.parse_args()
    rows = measure(args.runs_dir)
    args.out.write_text(json.dumps(rows, indent=1) + '\n')
    for row in rows:
        print(
            f'  {row["corpus"]:<18} {row["method"]:<6} {row["arm"]:<11} '
            f'resolved {row["resolved_fraction"]:.3f}  E/kn {row["effective_resolution_per_kn"]:.2f}  '
            f'k>=20/kn {row["substantive_per_kn"]:.2f}',
        )
    print(f'Wrote {len(rows)} arms to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
