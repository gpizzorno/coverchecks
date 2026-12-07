#!/usr/bin/env python3
"""Gather the real-data configurations in the deposit's `runs/c3/` into the record files.

python scripts/merge_real_weight_arms.py      # runs/c3_{advogato,enron,enron_full}.json, runs/c3_controls.json

"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from eval_consensus_weighting import paired_difference

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import describe_cover, hub_placement, load_cover

RUNS = Path('runs')
SOURCE = RUNS / 'c3'
# exact Omega for the arms with a sampled Omega in their runs (`scripts/score_weight_arms_omega_exact.py`)
EXACT_OMEGA = RUNS / 'c3_omega_exact.json'
OMEGA_SUMMARY = ('omega_mean', 'omega_min', 'omega_max', 'omega_se', 'omega_boot_low', 'omega_boot_high')
# the runs' dataset stem -> the output name and the corpus
CORPORA: dict[str, tuple[str, str]] = {
    'advogato': ('c3_advogato.json', 'Advogato'),
    'enron': ('c3_enron.json', 'Enron (internal)'),
    'enron-full': ('c3_enron_full.json', 'Enron (full)'),
}
# configuration
REPORTED_DEPTH = 'r3h3'
DEPTHS = {'r3h3': '3/3', 'r10h50': '10/50'}
VIEWS = ('real', 'constant', 'perm1', 'perm2', 'perm3', 'perm4', 'perm5')
SEEDS = tuple(range(42, 62))
INDICES = ('omega', 'onmi_max')
# quality measures used to score every seed
MEASURES = {'q_ov': 'ov_modularity', 'q_dwo_w': 'dwo_modularity_w', 'q_dwo_unit': 'dwo_modularity'}
# bootstrap draws
DRAWS = 5000
# shape columns stored rounded by the runs, the distance a mean may sit from the exact mean
SHAPE_TOLERANCE = {
    'k': 5e-4,
    'k_above_floor': 5e-4,
    'max_size': 5e-4,
    'median_size': 5e-4,
    'debris_pct': 0.0505,
    'coverage_pct': 0.0505,
    'overlap_pct': 0.0505,
    'memberships_per_node': 0.0006,
}


def _name(stem: str, method: str, arm: str, view: str, depth: str | None) -> str:
    return f'{stem}_{method}_{arm}_{view}' + (f'_{depth}' if depth else '') + '.json'


def _row(stem: str, method: str, arm: str, view: str, depth: str | None) -> dict[str, Any]:
    path = SOURCE / _name(stem, method, arm, view, depth)
    rows = json.loads(path.read_text())
    if len(rows) != 1:
        msg = f'{path} holds {len(rows)} rows. The runs write one arm per file'
        raise ValueError(msg)
    row = rows[0]
    seeds = {seed for pair in row['agreement_pairs'] for seed in pair['seeds']}
    if row['n_seeds'] != len(SEEDS) or seeds != set(SEEDS):
        msg = f'{path}: seeds {sorted(seeds)} where the runs used {SEEDS[0]}-{SEEDS[-1]}'
        raise ValueError(msg)
    return _rescore(exact_omega(path.name, row))


_EXACT: dict[str, dict[str, Any]] = {}


def exact_omega(name: str, row: dict[str, Any]) -> dict[str, Any]:
    """Complete a row with an Omega sampled by the run, using the exact values. Others pass unchanged."""
    if 'omega_mean' in row:
        return row
    if not _EXACT:
        if not EXACT_OMEGA.exists():
            msg = f'{name} carries a sampled Omega only. Run scripts/score_weight_arms_omega_exact.py first'
            raise FileNotFoundError(msg)
        _EXACT.update({arm['file']: arm for arm in json.loads(EXACT_OMEGA.read_text())['arms']})
    exact = _EXACT.get(name)
    if exact is None:
        msg = f'{name} carries a sampled Omega only, and {EXACT_OMEGA} has no exact record for it'
        raise ValueError(msg)
    by_seeds = {tuple(pair['seeds']): pair['omega'] for pair in exact['pairs']}
    if set(by_seeds) != {tuple(pair['seeds']) for pair in row['agreement_pairs']}:
        msg = f'{name}: the exact record scores other seed pairs than the run'
        raise ValueError(msg)
    pairs = [{**pair, 'omega': by_seeds[tuple(pair['seeds'])]} for pair in row['agreement_pairs']]
    return {**row, **{key: exact[key] for key in OMEGA_SUMMARY}, 'agreement_pairs': pairs, 'omega_method': 'moments'}


_GRAPHS: dict[str, Any] = {}


def _graph(row: dict[str, Any]) -> Any:
    """Load the graph used by an arm, once per graph and options."""
    key = json.dumps([row['graph'], row.get('options') or {}], sort_keys=True)
    if key not in _GRAPHS:
        _GRAPHS[key] = load_dataset(row['graph'], Path('data'), row.get('options') or {})
    return _GRAPHS[key]


def _rescore(row: dict[str, Any]) -> dict[str, Any]:
    """Recompute an arm's shape means and seed 42's hub placements from its kept covers."""
    graph = _graph(row)
    by_name = {str(node): node for node in graph}
    paths = {int(json.loads(path.read_text())['seed']): path for path in Path(row['covers_dir']).glob('*.json')}
    if set(paths) != set(SEEDS):
        msg = f'{row["covers_dir"]} holds seeds {sorted(paths)}, not {SEEDS[0]}-{SEEDS[-1]}'
        raise ValueError(msg)
    covers = []
    for seed in SEEDS:
        cover = load_cover(paths[seed])
        covers.append({label: [by_name[str(node)] for node in members] for label, members in cover.items()})
    shapes = [describe_cover(graph, cover) for cover in covers]
    mean = {key: fmean(shape[key] for shape in shapes) for key in shapes[0]}
    for key, tolerance in SHAPE_TOLERANCE.items():
        if abs(mean[key] - row[key]) > tolerance:
            msg = f'{row["covers_dir"]}: {key} recomputes to {mean[key]} against the stored {row[key]}'
            raise ValueError(msg)
    # the stored hubs were ranked by in + out degree, but each is still a node of seed 42's cover
    first = {}
    for members in covers[0].values():
        for node in members:
            first.setdefault(str(node), []).append(len(members))
    for hub in row['hubs']:
        sizes = sorted(first.get(hub['node'], []), reverse=True)
        if len(sizes) != hub['n_memberships'] or sizes[:5] != hub['community_sizes']:
            msg = f"{row['covers_dir']}: hub {hub['node']} is placed differently in seed 42's cover"
            raise ValueError(msg)
    k_std = (sum((shape['k'] - mean['k']) ** 2 for shape in shapes) / len(shapes)) ** 0.5
    return {
        **row,
        **mean,
        'k_std': k_std,
        **hub_placement(graph, covers[0]),
        'rescored': 'shape and hubs recomputed from the kept covers (scripts/merge_real_weight_arms.py)',
    }


def _matrix(row: dict[str, Any], index: str) -> list[list[float]]:
    """Seed-by-seed agreement under one index (Omega exact on every arm, by :func:`exact_omega`)."""
    position = {seed: i for i, seed in enumerate(SEEDS)}
    matrix = [[1.0] * len(SEEDS) for _ in SEEDS]
    for pair in row['agreement_pairs']:
        i, j = (position[seed] for seed in pair['seeds'])
        matrix[i][j] = matrix[j][i] = float(pair[index])
    return matrix


def _per_seed(row: dict[str, Any], key: str) -> list[float]:
    by_seed = {int(s['seed']): float(s[key]) for s in row['per_seed_quality']}
    return [by_seed[seed] for seed in SEEDS]


def paired_mean_difference(first: list[float], second: list[float], seed: int = 42) -> dict[str, float]:
    """Return the interval on the mean of `first` minus `second` over seeds, resampling the same seeds for both."""
    rng = random.Random(seed)
    count = len(first)
    replicates = sorted(
        fmean(first[i] - second[i] for i in indices)
        for indices in ([rng.randrange(count) for _ in range(count)] for _ in range(DRAWS))
    )
    return {
        'difference': fmean(a - b for a, b in zip(first, second, strict=True)),
        'low': replicates[int(0.025 * DRAWS)],
        'high': replicates[int(0.975 * DRAWS) - 1],
        'share_positive': sum(1 for r in replicates if r > 0) / DRAWS,
    }


def _summary(row: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Summarize one arm's shape, agreement, and quality, and its paired difference from `baseline` unless it is it."""
    seeds = row['per_seed_quality']
    summary = {
        'n_seeds': row['n_seeds'],
        'k': row['k'],
        'k_above_floor': row['k_above_floor'],
        'debris_pct': row['debris_pct'],
        'overlap_pct': row['overlap_pct'],
        'max_size': row['max_size'],
        'omega': row['omega_mean'],
        'omega_low': row['omega_boot_low'],
        'omega_high': row['omega_boot_high'],
        'omega_sampled': False,
        'omega_method': row.get('omega_method', 'enumeration'),
        'onmi_max': row['onmi_max_mean'],
        'onmi_max_low': row['onmi_max_boot_low'],
        'onmi_max_high': row['onmi_max_boot_high'],
        **{name: fmean(s[key] for s in seeds) for name, key in MEASURES.items()},
    }
    if row is not baseline:
        summary['versus_unweighted'] = {
            **{index: paired_difference(_matrix(row, index), _matrix(baseline, index)) for index in INDICES},
            **{
                name: paired_mean_difference(_per_seed(row, key), _per_seed(baseline, key))
                for name, key in MEASURES.items()
            },
        }
    return summary


def main() -> int:
    """Write the reported arms per corpus and every arm's summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    controls = []
    for stem, (out, corpus) in CORPORA.items():
        reported = [
            _row(stem, method, arm, 'real', REPORTED_DEPTH if method == 'oslom' else None)
            for method in ('oslom', 'slpa')
            for arm in ('unweighted', 'weighted')
        ]
        (RUNS / out).write_text(json.dumps(reported, indent=1))
        print(f'{corpus}: {len(reported)} reported arms -> runs/{out}')
        for method in ('oslom', 'slpa'):
            for depth in DEPTHS if method == 'oslom' else (None,):
                baseline = _row(stem, method, 'unweighted', 'real', depth)
                where = {'corpus': corpus, 'method': method, 'depth': DEPTHS[depth] if depth else None}
                controls.append({**where, 'arm': 'unweighted', 'view': 'real', **_summary(baseline, baseline)})
                for view in VIEWS:
                    row = _row(stem, method, 'weighted', view, depth)
                    controls.append({**where, 'arm': 'weighted', 'view': view, **_summary(row, baseline)})
    (RUNS / 'c3_controls.json').write_text(json.dumps(controls, indent=1))
    print(f'{len(controls)} arms in summary -> runs/c3_controls.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
