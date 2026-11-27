#!/usr/bin/env python3
"""Score SLPA, ego-splitting, and CD-DAWN with and without the graph's weights on the weighted planted suite.

python scripts/analyse_weighted_methods.py      # runs/weighted_methods.json

"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

# the run-directory prefix of each method, and its printed name, in the order the cells are written
METHODS = {'wmet_cddawn_': 'CD-DAWN', 'wmet_egosplit_': 'ego-splitting', 'wbat_slpa_': 'SLPA'}
ARMS = {'none': 'unweighted', 'real': 'weighted'}
RUN_DIR = re.compile(
    r'(?P<prefix>' + '|'.join(METHODS) + r')(?:(?P<real>r\d\d)_)?(?P<graph>wlfr_mu(?P<mu>\d+)_on(?P<on>\d+)_om2)$',
)
# the suite's graphs have 1,000 nodes; the planted overlap is stated as a percentage of them
NODES = 1000


def reduce_sweep(run_dir: Path) -> dict[str, object]:
    """Return one sweep's two arms reduced by the matched protocol, refusing a sweep with a setting missing."""
    match = RUN_DIR.match(run_dir.name)
    if match is None:
        msg = f'{run_dir.name} is not a weighted-methods sweep'
        raise ValueError(msg)
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    with (run_dir / 'results.csv').open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['weights'] in ARMS]
    expected = len(rows) // len(ARMS)
    arms = {}
    for value, arm in ARMS.items():
        mine = [row for row in rows if row['weights'] == value]
        if len(mine) != expected or len(rows) % len(ARMS):
            msg = f'{run_dir.name}: {len(mine)} settings with weights {value}, of {len(rows)} rows'
            raise ValueError(msg)
        best = max(mine, key=lambda row: float(row['gt_omega_mean']))
        arms[arm] = {
            'accuracy': float(best['gt_omega_mean']),
            'overlap_pct': float(best['overlap_mean']),
            'settings': len(mine),
        }
    return {
        'method': METHODS[match['prefix']],
        'graph': match['graph'],
        'realisation': int((match['real'] or 'r00')[1:]),
        'mu': int(match['mu']) / 100,
        'planted_overlap_pct': 100 * int(match['on']) / NODES,
        'seeds': int(manifest['n_seeds']),
        **arms,
    }


def main() -> int:
    """Reduce every sweep of the three methods on the weighted suite and write the paired arms."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=Path('runs/weighted_methods.json'))
    args = parser.parse_args()
    cells = [
        reduce_sweep(path)
        for prefix in METHODS
        for path in sorted(args.runs.glob(f'{prefix}*'))
        if path.is_dir() and RUN_DIR.match(path.name)
    ]
    counts = {name: sum(c['method'] == name for c in cells) for name in METHODS.values()}
    campaign = 'C31 (weighted-methods), and SLPA from C1 (weighted-battery)'
    args.out.write_text(json.dumps({'campaign': campaign, 'cells': cells}, indent=1) + '\n')
    print(f'{counts} graph realisations -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
