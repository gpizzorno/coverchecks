#!/usr/bin/env python3
"""Consolidate the reference-free battery on planted weights drawn from the real corpora's own distributions.

python scripts/analyse_realistic_battery.py --workers 8      # runs/realistic_battery.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).parent))
from analyse_weighted_battery import FIELDS, METHODS, _number

RUNS = Path('runs')
# each family's stem. `POWER_LAW_TILT` is the tilt the power-law suite was generated at.
FAMILIES: dict[str, str] = {'wlfr': 'power law', 'wenr': 'Enron', 'wadv': 'Advogato'}
POWER_LAW_TILT = 0.3
STEM = re.compile(
    r'(?:(?P<real>r0\d)_)?(?P<graph>(?:(?P<family>wenr|wadv)(?P<tilt>\d\d)_lfr|wlfr)'
    r'_mu(?P<mu>\d+)_on(?P<on>\d+)_om2)$',
)
# recorded for the paired arms and for each control: the fields the analysis reads, by `FIELDS`' names. The
# seed-bootstrap bounds, the unit-weight Q_dwo and the floor count `weighted_battery.json` records are left out to
# keep the file small
PAIRED_FIELDS = ('accuracy', 'accuracy_nmi', 'accuracy_f1', 'omega', 'onmi', 'q_ov', 'q_dwo_w', 'k', 'overlap_pct')
CONTROL_FIELDS = ('accuracy', 'omega', 'q_ov', 'q_dwo_w', 'overlap_pct')
PERMUTATIONS = 5


def _row(row: dict[str, str], fields: tuple[str, ...]) -> list[float | None]:
    values = [_number(row[FIELDS[name]]) for name in fields]
    return [round(value, 6) if isinstance(value, float) else value for value in values]


def sweep(directory: Path, method: str) -> dict[str, Any]:
    """Return one sweep: the graph, and per setting both arms with the constant and permuted controls.

    Each cell is ``[setting, unweighted, weighted, constant, permuted, permuted_omega]``: the setting's values in
    `METHODS` order, the paired arms in `PAIRED_FIELDS` order, the controls in `CONTROL_FIELDS` order (the
    permuted arm as the mean over the five permutations), and every permutation's Omega.
    """
    prefix, setting_keys = METHODS[method]
    match = STEM.match(directory.name[len(prefix) :])
    if not match:
        msg = f'{directory} is not a weighted-battery sweep'
        raise ValueError(msg)
    by_setting: dict[tuple, dict[str, Any]] = {}
    seeds_run: set[int] = set()
    with (directory / 'results.csv').open() as handle:
        for row in csv.DictReader(handle):
            arms = by_setting.setdefault(tuple(row[key] for key in setting_keys), {'permuted': {}})
            view = row['weights']
            if view == 'permuted':
                arms['permuted'][int(float(row['weights_seed']))] = row
            else:
                arms[view] = row
            seeds_run.add(int(row['n_seeds']))
    if len(seeds_run) != 1:
        msg = f'{directory}: settings ran different seed counts {sorted(seeds_run)}'
        raise ValueError(msg)

    cells = []
    for setting, arms in sorted(by_setting.items()):
        if not {'none', 'real', 'constant'} <= set(arms) or len(arms['permuted']) != PERMUTATIONS:
            msg = f'{directory}: setting {setting} lacks a view ({sorted(arms)}, {len(arms["permuted"])} permutations)'
            raise ValueError(msg)
        permuted = [_row(row, CONTROL_FIELDS) for _, row in sorted(arms['permuted'].items())]
        mean = [
            round(statistics.fmean(cast('float', seed[i]) for seed in permuted), 6)
            if all(seed[i] is not None for seed in permuted)
            else None
            for i in range(len(CONTROL_FIELDS))
        ]
        cells.append(
            [
                [float(v) for v in setting],
                _row(arms['none'], PAIRED_FIELDS),
                _row(arms['real'], PAIRED_FIELDS),
                _row(arms['constant'], CONTROL_FIELDS),
                mean,
                [seed[CONTROL_FIELDS.index('omega')] for seed in permuted],
            ],
        )
    return {
        'method': method,
        'family': FAMILIES[match['family'] or 'wlfr'],
        'tilt': int(match['tilt']) / 100 if match['tilt'] else POWER_LAW_TILT,
        'graph': match['graph'],
        'realisation': int((match['real'] or 'r00')[1:]),
        'mu': int(match['mu']) / 100,
        'planted_overlap_pct': int(match['on']) / 10,
        'seeds': next(iter(seeds_run)),
        'cells': cells,
    }


def main() -> int:
    """Consolidate every OSLOM and Leiden sweep of the three weight families into one file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=RUNS / 'realistic_battery.json')
    args = parser.parse_args()

    jobs = []
    for method, (prefix, _) in METHODS.items():
        directories = sorted(d for d in RUNS.glob(f'{prefix}*') if STEM.match(d.name[len(prefix) :]))
        missing = [d.name for d in directories if not (d / 'results.csv').exists()]
        if missing:
            msg = f'{len(missing)} {method} sweeps are not collected, e.g. {missing[0]}'
            raise SystemExit(msg)
        jobs += [(d, method) for d in directories]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sweeps = list(pool.map(sweep, *zip(*jobs, strict=True)))

    graphs: dict[str, dict[str, int]] = {}
    for one in sweeps:
        family = graphs.setdefault(one['method'], {})
        family[f'{one["family"]} {one["tilt"]}'] = family.get(f'{one["family"]} {one["tilt"]}', 0) + 1
    args.out.write_text(
        json.dumps(
            {
                'campaign': 'the real-weight suite, with the weighted planted suite as its power-law family',
                'setting_keys': {method: list(keys) for method, (_, keys) in METHODS.items()},
                'paired_fields': list(PAIRED_FIELDS),
                'control_fields': list(CONTROL_FIELDS),
                'permutations': PERMUTATIONS,
                'graph_realisations': graphs,
                'sweeps': sweeps,
            },
            separators=(',', ':'),
        ),
    )
    print(f'{sum(len(one["cells"]) for one in sweeps)} cells in {len(sweeps)} sweeps -> {args.out}: {graphs}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
