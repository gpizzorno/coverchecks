#!/usr/bin/env python3
"""Consolidate the reference-free battery on the weighted planted suite, where accuracy is known.

python scripts/analyse_weighted_battery.py --workers 8      # runs/weighted_battery.json
python scripts/analyse_weighted_battery.py --extension     # runs/weighted_battery_extended.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from coverchecks.cover_store import find_cover, prefetch
from coverchecks.datasets import load_ground_truth
from coverchecks.diagnostics import resolution
from coverchecks.metrics.covers import nodes_to_comms_dict

RUNS = Path('runs')
# the arms compared, as the sweeps record `weights`
ARMS = ('none', 'real')
# per method: the sweep prefix and the columns that identify a setting within a depth
METHODS: dict[str, tuple[str, tuple[str, ...]]] = {
    'OSLOM': ('wbat_oslom_', ('threshold', 'coverage', 'runs', 'higher_runs')),
    'Leiden': ('wbat_leiden_', ('resolution',)),
}
# campaign `weighted-extended`: Leiden's grid past its top, read with `--extension`
EXTENSION: dict[str, tuple[str, tuple[str, ...]]] = {'Leiden': ('wext_leiden_', ('resolution',))}
# recorded per arm
FIELDS: dict[str, str] = {
    'accuracy': 'gt_omega_mean',
    'accuracy_nmi': 'gt_onmi_mean',
    'accuracy_f1': 'gt_f1_mean',
    'omega': 'omega_mean',
    'omega_low': 'omega_boot_low',
    'omega_high': 'omega_boot_high',
    'onmi': 'onmi_max_mean',
    'onmi_low': 'onmi_max_boot_low',
    'onmi_high': 'onmi_max_boot_high',
    'q_ov': 'ov_modularity_mean',
    'q_dwo_w': 'dwo_modularity_w_mean',
    'q_dwo_unit': 'dwo_modularity_mean',
    'k': 'shape_k_mean',
    'k_floor': 'shape_k_above_floor_mean',
    'overlap_pct': 'shape_overlap_pct_mean',
    'debris_pct': 'shape_debris_pct_mean',
}
# each arm is written as a row of these values, in this order (`resolution` is None for Leiden)
COLUMNS = (*FIELDS, 'resolution')
STEM = re.compile(r'(?:(?P<real>r0\d)_)?(?P<graph>wlfr_mu(?P<mu>\d+)_on(?P<on>\d+)_om2)$')


def _number(text: str) -> float | None:
    return float(text) if text not in ('', None) else None


def sweep(directory: Path, method: str, extension: bool = False) -> list[dict[str, Any]]:  # noqa: FBT001
    """Return one sweep's paired cells: both arms of every setting, with coarseness from the covers."""
    prefix, setting_keys = (EXTENSION if extension else METHODS)[method]
    stem = directory.name[len(prefix) :]
    match = STEM.match(stem)
    if not match:
        msg = f'{directory} is not a weighted-suite sweep'
        raise ValueError(msg)
    with (directory / 'results.csv').open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['weights'] in ARMS]
    n_nodes = None
    if method == 'OSLOM':
        truth = load_ground_truth(f'lfr:{stem}', 'data')
        assert truth is not None
        n_nodes = len({node for members in truth.values() for node in members})

    by_setting: dict[tuple, dict[str, list[float | None]]] = {}
    seeds_run: set[int] = set()
    for row in rows:
        arm = {name: _number(row[column]) for name, column in FIELDS.items()}
        covers = find_cover(directory, row['combination_id'])
        if n_nodes is not None:
            if covers is None:
                msg = f'{directory.name}: the cover of {row["combination_id"]} is missing: every OSLOM cover of both arms is kept'
                raise FileNotFoundError(msg)
            # The harness writes each seed's cover node -> communities.
            seeds = [nodes_to_comms_dict(seed) for seed in json.loads(covers.read_text())]
            if len(seeds) != int(row['n_seeds']):
                msg = f'{covers} holds {len(seeds)} covers for {row["n_seeds"]} seeds'
                raise ValueError(msg)
            arm['resolution'] = statistics.fmean(
                resolution(cover, n_nodes)['effective_resolution_per_kn'] for cover in seeds
            )
        values = [arm.get(name) for name in COLUMNS]
        by_setting.setdefault(tuple(row[key] for key in setting_keys), {})[row['weights']] = [
            round(value, 6) if isinstance(value, float) else value for value in values
        ]
        seeds_run.add(int(row['n_seeds']))

    if len(seeds_run) != 1:
        msg = f'{directory}: settings ran different seed counts {sorted(seeds_run)}'
        raise ValueError(msg)
    cells = []
    for setting, arms in sorted(by_setting.items()):
        if set(arms) != set(ARMS):
            msg = f'{directory}: setting {setting} lacks an arm ({sorted(arms)})'
            raise ValueError(msg)
        cells.append(
            {
                'method': method,
                'graph': match['graph'],
                'realisation': int((match['real'] or 'r00')[1:]),
                'mu': int(match['mu']) / 100,
                'planted_overlap_pct': int(match['on']) / 10,
                'setting': dict(zip(setting_keys, (float(v) for v in setting), strict=True)),
                'unweighted': arms['none'],
                'weighted': arms['real'],
                'seeds': next(iter(seeds_run)),
            },
        )
    return cells


def main() -> int:
    """Consolidate every weighted-battery sweep of both methods into one file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--extension', action='store_true', help="campaign weighted-extended's sweeps only")
    args = parser.parse_args()
    out = args.out or RUNS / ('weighted_battery_extended.json' if args.extension else 'weighted_battery.json')
    methods = EXTENSION if args.extension else METHODS

    jobs = []
    for method, (prefix, _) in methods.items():
        directories = sorted(d for d in RUNS.glob(f'{prefix}*wlfr_*') if STEM.match(d.name[len(prefix) :]))
        missing = [d.name for d in directories if not (d / 'results.csv').exists()]
        if missing:
            msg = f'{len(missing)} {method} sweeps are not collected, e.g. {missing[0]}'
            raise SystemExit(msg)
        jobs += [(d, method) for d in directories]
    # Covers are read from the archives wherever a sweep's loose `covers/` folder is missing.
    prefetch(d for d, _ in jobs if not (d / 'covers').is_dir())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cells = [
            cell for part in pool.map(sweep, *zip(*jobs, strict=True), [args.extension] * len(jobs)) for cell in part
        ]

    counts = {method: sum(1 for c in cells if c['method'] == method) for method in methods}
    graphs = {
        method: len({(c['graph'], c['realisation']) for c in cells if c['method'] == method}) for method in methods
    }
    campaign = 'weighted-extended' if args.extension else 'C1 weighted-battery'
    out.write_text(
        json.dumps(
            {'campaign': campaign, 'arms': list(ARMS), 'fields': list(COLUMNS), 'graphs': graphs, 'cells': cells},
            separators=(',', ':'),
        ),
    )
    print(f'{counts} paired cells over {graphs} graph realisations -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
