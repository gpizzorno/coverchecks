#!/usr/bin/env python3
"""Consolidate the contrast and weights-only suites, which locate the point at which withholding the edge weights stops helping.

python scripts/analyse_weight_map.py --workers 8      # runs/weight_map.json

"""

from __future__ import annotations

import argparse
import csv
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

RUNS = Path('runs')
PREFIX = 'wmap_'
ARMS = ('none', 'real')
# per method: the columns that identify a setting within a depth
SETTINGS: dict[str, tuple[str, ...]] = {
    'OSLOM': ('threshold', 'coverage'),
    'Leiden': ('resolution',),
}
# recorded per arm and setting: the reader's name -> the sweep's column
FIELDS: dict[str, str] = {
    'accuracy': 'gt_omega_mean',
    'accuracy_nmi': 'gt_onmi_mean',
    'accuracy_f1': 'gt_f1_mean',
    'overlap_pct': 'shape_overlap_pct_mean',
}
# each method's settings
GRID: dict[str, list[list[float]]] = {
    'OSLOM': [[threshold, coverage] for threshold in (0.05, 0.1, 0.2) for coverage in (0.1, 0.3, 0.5, 0.7, 0.9)],
    'Leiden': [[resolution] for resolution in (0.5, 1.0, 1.5, 2.0)],
}
# the contents required of each suite, per method: graphs (realizations x cells) and settings per depth
EXPECTED_GRAPHS = {'map': 1400, 'weight-only': 640}
EXPECTED_SETTINGS = {'OSLOM': 15, 'Leiden': 4}
MAP = re.compile(r'(?:(?P<real>r0\d)_)?(?P<graph>wmu(?P<wmu>\d+)_lfr_mu(?P<mu>\d+)_on(?P<on>\d+)_om2)$')
WEIGHT_ONLY = re.compile(
    r'(?:(?P<real>r0\d)_)?(?P<graph>wo_(?P<spread>[pn])(?P<size>[sl])_w(?P<wmu>\d+)_lfr_rand_on(?P<on>\d+)_om2)$',
)
# the weight-only suite's two channels and two community sizes
CHANNELS = {'p': 'power law', 'n': 'two-level'}
COMMUNITIES = {'s': '30-100', 'l': '150-300'}


def identify(stem: str) -> dict[str, Any]:
    """Name the suite, graph, and design point encoded by a sweep's dataset stem."""
    if match := MAP.match(stem):
        return {
            'suite': 'map',
            'graph': match['graph'],
            'mu': int(match['mu']) / 100,
            'channel': 'power law',
            'communities': '30-100',
            **_common(match),
        }
    if match := WEIGHT_ONLY.match(stem):
        return {
            'suite': 'weight-only',
            'graph': match['graph'],
            'mu': None,
            'channel': CHANNELS[match['spread']],
            'communities': COMMUNITIES[match['size']],
            **_common(match),
        }
    msg = f'{stem} is not a weight-map or weight-only graph'
    raise ValueError(msg)


def _common(match: re.Match[str]) -> dict[str, Any]:
    return {
        'realisation': int((match['real'] or 'r00')[1:]),
        'weight_mu': int(match['wmu']) / 100,
        'planted_overlap_pct': int(match['on']) / 10,
    }


def _number(text: str) -> float | None:
    return float(text) if text not in ('', None) else None


def sweep(directory: Path) -> list[dict[str, Any]]:
    """Return one sweep's cells, one per depth: every setting's fields for both arms."""
    method = {'oslom': 'OSLOM', 'leiden': 'Leiden'}[directory.name[len(PREFIX) :].split('_', 1)[0]]
    stem = directory.name[len(PREFIX) + len(method) + 1 :]
    where = identify(stem)
    with (directory / 'results.csv').open() as handle:
        rows = [row for row in csv.DictReader(handle) if row['weights'] in ARMS]
    seeds = {int(row['n_seeds']) for row in rows}
    if len(seeds) != 1:
        msg = f'{directory}: settings ran different seed counts {sorted(seeds)}'
        raise ValueError(msg)

    by_depth: dict[str | None, dict[tuple, dict[str, list]]] = {}
    for row in rows:
        depth = f'{int(float(row["runs"]))}/{int(float(row["higher_runs"]))}' if method == 'OSLOM' else None
        setting = tuple(float(row[key]) for key in SETTINGS[method])
        by_depth.setdefault(depth, {}).setdefault(setting, {})[row['weights']] = [
            _number(row[column]) for column in FIELDS.values()
        ]

    cells = []
    for depth, settings in sorted(by_depth.items(), key=lambda item: str(item[0])):
        if len(settings) != EXPECTED_SETTINGS[method]:
            msg = f'{directory} at depth {depth}: {len(settings)} settings, not {EXPECTED_SETTINGS[method]}'
            raise ValueError(msg)
        ordered = sorted(settings)
        lacking = [setting for setting in ordered if set(settings[setting]) != set(ARMS)]
        if lacking:
            msg = f'{directory}: setting {lacking[0]} lacks an arm'
            raise ValueError(msg)
        if [list(setting) for setting in ordered] != GRID[method]:
            msg = f'{directory} at depth {depth}: settings {ordered} are not the campaign grid'
            raise ValueError(msg)
        cells.append(
            {
                'method': method,
                'stem': stem,
                **where,
                'depth': depth,
                'unweighted': [settings[setting]['none'] for setting in ordered],
                'weighted': [settings[setting]['real'] for setting in ordered],
                'seeds': next(iter(seeds)),
            },
        )
    return cells


def main() -> int:
    """Consolidate every weight-map and weight-only sweep of both methods into one file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=RUNS / 'weight_map.json')
    args = parser.parse_args()

    directories = sorted(RUNS.glob(f'{PREFIX}*'))
    missing = [d.name for d in directories if not (d / 'results.csv').exists()]
    if missing:
        msg = f'{len(missing)} sweeps are not collected, e.g. {missing[0]}'
        raise SystemExit(msg)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cells = [cell for part in pool.map(sweep, directories) for cell in part]

    graphs: dict[str, dict[str, int]] = {}
    for suite, expected in EXPECTED_GRAPHS.items():
        for method in SETTINGS:
            found = len({c['stem'] for c in cells if c['suite'] == suite and c['method'] == method})
            if found != expected:
                msg = f'{method} ran on {found} {suite} graphs, not {expected}'
                raise SystemExit(msg)
            graphs.setdefault(suite, {})[method] = found
    args.out.write_text(
        json.dumps(
            {
                'campaign': 'C2 weight-map',
                'arms': list(ARMS),
                'fields': list(FIELDS),
                'settings': {method: {'keys': list(keys), 'grid': GRID[method]} for method, keys in SETTINGS.items()},
                'graphs': graphs,
                'cells': cells,
            },
            separators=(',', ':'),
        ),
    )
    print(f'{len(cells)} cells over {graphs} graphs -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
