#!/usr/bin/env python3
"""Calibrate the sampled Omega estimator against the exact index on real covers.

python scripts/calibrate_sampled_omega.py --workers 10      # runs/sampled_omega_calibration.json
python scripts/calibrate_sampled_omega.py --c3 --workers 8  # runs/sampled_omega_calibration_c3.json

"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import load_cover
from coverchecks.metrics.covers import node_universe
from coverchecks.metrics.omega_index import omega_index, omega_index_sampled, omega_terms_by_moments
from coverchecks.metrics.stability import seed_agreement_interval

# retained cover directories -> the graph they were detected on
COVER_SETS: dict[str, tuple[str, dict[str, Any]]] = {
    'enron_diagnostics_dwo_covers': ('enron', {'internal_only': True, 'min_weight': 1}),
    'enron_full_diagnostics_dwo_covers': ('enron', {'internal_only': False, 'min_weight': 1}),
}
SAMPLES = 2_000_000
DRAWS = 10
Z = 1.959963984540054


def calibrate(task: tuple[str, str, str, str, int, str]) -> dict[str, Any]:
    """Score one seed pair: its exact Omega and `DRAWS` independent estimates."""
    directory, first, second, runs, draws, data_dir = task
    name, options = COVER_SETS[directory]
    graph = load_dataset(name, data_dir, options)
    nodes = sorted(graph.nodes())
    a, b = load_cover(Path(runs) / directory / first), load_cover(Path(runs) / directory / second)
    exact = omega_index(a, b, nodes=nodes)
    estimates = []
    for draw in range(draws):
        estimate = omega_index_sampled(a, b, nodes=nodes, samples=SAMPLES, seed=1000 + draw)
        se = (estimate.high - estimate.low) / (2 * Z)
        estimates.append(
            {
                'seed': 1000 + draw,
                'omega': estimate.omega,
                'low': estimate.low,
                'high': estimate.high,
                'covered': estimate.low <= exact <= estimate.high,
                'z': (estimate.omega - exact) / se,
            },
        )
    return {
        'directory': directory,
        'pair': [first, second],
        'n_nodes': len(nodes),
        'exact': exact,
        'estimates': estimates,
    }


# seed pairs per estimated arm given fresh draws for coverage: disjoint, so that no cover is reused
COVERAGE_PAIRS = 5


def _exact(value_terms: tuple[float, float]) -> float:
    observed, expected = value_terms
    return 1.0 if expected >= 1.0 else (observed - expected) / (1.0 - expected)


def _c3_arms(runs: Path) -> list[tuple[str, dict[str, Any]]]:
    """Return every `runs/c3` row with an estimated stability, and the file holding it."""
    found = []
    for path in sorted((runs / 'c3').glob('*.json')):
        rows = json.loads(path.read_text())
        found += [
            (path.name, row)
            for row in (rows if isinstance(rows, list) else [rows])
            if row.get('omega_sampled_mean') is not None
        ]
    return found


def _c3_covers(row: dict[str, Any]) -> tuple[list[int], list[dict[Any, list[Any]]]]:
    """Return the seeds and the arm's covers in seed order, from the directory recorded in the row."""
    directory = Path(row['covers_dir'])
    files = sorted(directory.glob('*.json'), key=lambda p: int(p.stem.rsplit('_s', 1)[1]))
    return [int(p.stem.rsplit('_s', 1)[1]) for p in files], [load_cover(p) for p in files]


def c3_exact(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Score every seed pair of one estimated arm exactly, beside the estimate recorded for it."""
    name, row = task
    seeds, covers = _c3_covers(row)
    recorded_seeds = {s for pair in row['agreement_pairs'] for s in pair['seeds']}
    if recorded_seeds != set(seeds) or len(row['agreement_pairs']) != len(seeds) * (len(seeds) - 1) // 2:
        msg = f'{name}: the covers on disk ({len(seeds)} seeds) are not the ones used to score the row'
        raise ValueError(msg)
    nodes = node_universe(*covers)
    # the exact path's universe (`pairwise_agreements`: every cover's nodes) and the sampled path's (each pair's)
    # are the same set only when every cover places every node
    if any(set(node_universe(cover)) != set(nodes) for cover in covers):
        msg = f'{name}: the covers place different nodes, so the two universes differ'
        raise ValueError(msg)
    index = {seed: i for i, seed in enumerate(seeds)}
    pairs: list[dict[str, Any]] = []
    for recorded in row['agreement_pairs']:
        i, j = (index[s] for s in recorded['seeds'])
        pairs.append(
            {
                'seeds': recorded['seeds'],
                'i': i,
                'j': j,
                'exact': _exact(omega_terms_by_moments(covers[i], covers[j], nodes)),
                'recorded': recorded['omega_sampled'],
            },
        )
    summary = seed_agreement_interval([(p['i'], p['j'], p['exact']) for p in pairs], len(seeds))
    return {
        'file': name,
        'graph': row['graph'],
        'method': row['method'],
        'arm': row['arm'],
        'n_nodes': len(nodes),
        'seeds': seeds,
        'exact': {
            'mean': summary.mean,
            'min': summary.minimum,
            'max': summary.maximum,
            'se': summary.jackknife_se,
            'boot_low': summary.low,
            'boot_high': summary.high,
        },
        'recorded': {key: row[f'omega_sampled_{key}'] for key in ('mean', 'min', 'max', 'se', 'boot_low', 'boot_high')},
        'samples': row['omega_samples'],
        'sample_seed': row['omega_sample_seed'],
        'pairs': [{k: p[k] for k in ('seeds', 'exact', 'recorded')} for p in pairs],
    }


def c3_coverage(task: tuple[str, dict[str, Any], int, int, int]) -> dict[str, Any]:
    """Draw fresh estimates on one seed pair of one estimated arm, each interval checked against the exact value."""
    name, row, i, j, draws = task
    seeds, covers = _c3_covers(row)
    nodes = node_universe(*covers)
    exact = _exact(omega_terms_by_moments(covers[i], covers[j], nodes))
    estimates = []
    for draw in range(draws):
        estimate = omega_index_sampled(covers[i], covers[j], samples=SAMPLES, seed=1000 + draw)
        se = (estimate.high - estimate.low) / (2 * Z)
        estimates.append(
            {
                'seed': 1000 + draw,
                'omega': estimate.omega,
                'low': estimate.low,
                'high': estimate.high,
                'covered': estimate.low <= exact <= estimate.high,
                'z': (estimate.omega - exact) / se,
            },
        )
    return {'file': name, 'seeds': [seeds[i], seeds[j]], 'exact': exact, 'estimates': estimates}


def run_c3(runs: Path, draws: int, workers: int, out: Path) -> None:
    """Score the `runs/c3` estimated arms exactly and calibrate the estimator on their covers."""
    arms = _c3_arms(runs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        exact = list(pool.map(c3_exact, arms))
        tasks = [(name, row, 2 * k, 2 * k + 1, draws) for name, row in arms for k in range(COVERAGE_PAIRS)]
        coverage = list(pool.map(c3_coverage, tasks))
    estimates = [e for pair in coverage for e in pair['estimates']]
    payload = {
        'samples': SAMPLES,
        'draws': draws,
        'arms': exact,
        'coverage': coverage,
        'covered': sum(e['covered'] for e in estimates),
        'intervals': len(estimates),
    }
    out.write_text(json.dumps(payload, indent=1) + '\n')
    errors = [p['recorded'] - p['exact'] for arm in exact for p in arm['pairs']]
    print(
        f'{len(exact)} arms, {len(errors)} seed pairs scored exactly. Recorded estimates: mean error '
        f'{sum(errors) / len(errors):+.5f}, largest {max(map(abs, errors)):.5f}',
    )
    print(f'{payload["covered"]} of {payload["intervals"]} fresh intervals cover the exact value. Wrote {out}')


def main() -> int:
    """Calibrate over every seed pair of every retained arm."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', default='runs')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--draws', type=int, default=DRAWS)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument(
        '--c3',
        action='store_true',
        help='the estimated SLPA arms of runs/c3, exactly, and the estimator on them',
    )
    args = parser.parse_args()
    if args.c3:
        run_c3(
            Path(args.runs_dir),
            args.draws,
            args.workers,
            args.out or Path(args.runs_dir) / 'sampled_omega_calibration_c3.json',
        )
        return 0
    args.out = args.out or Path('runs/sampled_omega_calibration.json')
    tasks = []
    for directory in COVER_SETS:
        files = sorted(p.name for p in (Path(args.runs_dir) / directory).glob('*.json'))
        arms: dict[str, list[str]] = {}
        for name in files:
            arms.setdefault(name.rsplit('_s', 1)[0], []).append(name)
        for covers in arms.values():
            tasks += [
                (directory, x, y, args.runs_dir, args.draws, args.data_dir)
                for x, y in itertools.combinations(covers, 2)
            ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pairs = list(pool.map(calibrate, tasks))
    estimates = [e for pair in pairs for e in pair['estimates']]
    payload = {
        'samples': SAMPLES,
        'draws': args.draws,
        'pairs': pairs,
        'covered': sum(e['covered'] for e in estimates),
        'intervals': len(estimates),
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'{payload["covered"]} of {payload["intervals"]} intervals cover the exact value. Wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
