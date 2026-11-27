#!/usr/bin/env python3
"""Record where the DC-SBM puts the planted overlapping nodes, on the two-membership LFR suite.

python scripts/eval_dcsbm_overlap_blocks.py          # runs/dcsbm_overlap_blocks.json

"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.cover_store import cover_file, prefetch
from coverchecks.diagnostics import load_sweep_covers

ROOT = Path(__file__).resolve().parents[1]
# the two-membership suite's sweeps, realisation 0 and every replicate, at 1,000 nodes
SWEEPS = ('pdcs_dcsbm_lfr_mu*_on*_om2', 'pdcs_dcsbm_r[0-9][0-9]_lfr_mu*_on*_om2')
SUITE = ROOT / 'data' / 'lfr-benchmarks'
# mixing levels
MU_MAX = 0.4


def _record(run_dir: Path) -> dict[str, Any] | None:
    rows = list(csv.DictReader((run_dir / 'results.csv').open()))
    stem = rows[0]['graph_label']
    benchmark = load_lfr(SUITE / f'{stem}.json.gz')
    mu = float(benchmark.params['mu'])
    if mu > MU_MAX:
        return None
    memberships: dict[Any, int] = {}
    for members in benchmark.ground_truth.values():
        for node in members:
            memberships[node] = memberships.get(node, 0) + 1
    overlapping = {node for node, count in memberships.items() if count > 1}

    def read(row: dict[str, str]) -> dict[str, Any]:
        covers = load_sweep_covers(cover_file(run_dir, row['combination_id']), benchmark.graph.nodes())
        in_own = [
            sum(len(set(members) & overlapping) for members in cover.values() if set(members) <= overlapping)
            for cover in covers
        ]
        return {
            'model': row['model'],
            'seeds': len(covers),
            'k_mean': fmean(len(cover) for cover in covers),
            # groups made up of overlapping nodes alone
            'share_in_own_groups': (fmean(in_own) / len(overlapping)) if overlapping else None,
            'gt_omega': float(row['gt_omega_mean']),
        }

    return {
        'stem': stem,
        'mu': mu,
        'planted_overlap_pct': 100 * len(overlapping) / len(memberships),
        'planted_k': len(benchmark.ground_truth),
        'overlapping_nodes': len(overlapping),
        'readings': {
            'default': read(min(rows, key=lambda row: float(row['dcsbm_dl_mean']))),
            'matched': read(max(rows, key=lambda row: float(row['gt_omega_mean']))),
        },
    }


def main() -> int:
    """Read every sweep of the suite at mu <= MU_MAX and write one record per graph."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'dcsbm_overlap_blocks.json')
    args = parser.parse_args()
    run_dirs = sorted({path for pattern in SWEEPS for path in args.runs.glob(pattern)})
    prefetch(run_dirs)
    records = [record for record in map(_record, run_dirs) if record is not None]
    if not records:
        msg = f'no DC-SBM sweeps of the two-membership suite under {args.runs}'
        raise SystemExit(msg)
    readings = {'default': 'the form with the shorter description', 'matched': 'the form with the higher mean Omega'}
    args.out.write_text(
        json.dumps({'campaign': 'C32', 'mu_max': MU_MAX, 'readings': readings, 'records': records}, indent=1) + '\n',
    )
    print(f'{len(records)} graphs at mu <= {MU_MAX} -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
