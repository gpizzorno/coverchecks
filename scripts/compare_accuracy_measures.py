#!/usr/bin/env python3
"""Measure what a hard-partition index loses when it is applied to an overlapping cover.

python scripts/compare_accuracy_measures.py [--out runs/accuracy_measures.json]

"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

# sweep directories holding both indices on the same covers
SWEEPS = 'lfr_mu*_on*_om2'

# upper bound of each bin, as a percentage of nodes with more than one membership
BINS: tuple[tuple[float, str], ...] = (
    (1.0, '\\(\\leq 1\\)'),
    (10.0, '1--10'),
    (100.0, '\\(> 10\\)'),
)


def _cells(runs: Path) -> list[dict[str, float]]:
    """Collect every sweep cell carrying both indices and a detected-overlap figure."""
    cells = []
    for results in sorted(runs.glob(f'{SWEEPS}/results.csv')):
        with results.open() as handle:
            for row in csv.DictReader(handle):
                if not (row.get('ari_mean') and row.get('omega_mean')):
                    continue
                cells.append(
                    {
                        'ari': float(row['ari_mean']),
                        'omega': float(row['omega_mean']),
                        'overlap_pct': float(row.get('detected_overlap_pct') or 0.0),
                    },
                )
    return cells


def _summarise(cells: list[dict[str, float]], label: str) -> dict[str, Any]:
    """Reduce one bin to the two means and the gap between them."""
    return {
        'bin': label,
        'cells': len(cells),
        'overlap_pct': statistics.mean(c['overlap_pct'] for c in cells),
        'ari': statistics.mean(c['ari'] for c in cells),
        'omega': statistics.mean(c['omega'] for c in cells),
        'gap': statistics.mean(c['omega'] - c['ari'] for c in cells),
    }


def main() -> int:
    """Bin the sweep cells by detected overlap and write the two indices side by side."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=Path('runs/accuracy_measures.json'))
    args = parser.parse_args()

    cells = _cells(args.runs_dir)
    if not cells:
        msg = f'no sweep cells carrying both indices under {args.runs_dir}/{SWEEPS}'
        raise SystemExit(msg)

    rows, lower = [], -1.0
    for upper, label in BINS:
        chosen = [c for c in cells if lower < c['overlap_pct'] <= upper]
        if chosen:
            rows.append(_summarise(chosen, label))
        lower = upper

    payload = {
        'quantity': 'seed-to-seed agreement, not accuracy against a reference',
        'cells': len(cells),
        'overall': _summarise(cells, 'every cell'),
        'bins': rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n')

    print(f'{"detected overlap %":>20}{"cells":>8}{"ARI":>9}{"Omega":>9}{"gap":>9}')
    for row in [*rows, payload['overall']]:
        print(f'{row["bin"]:>20}{row["cells"]:>8}{row["ari"]:>9.4f}{row["omega"]:>9.4f}{row["gap"]:>9.4f}')
    print(f'\nWrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
