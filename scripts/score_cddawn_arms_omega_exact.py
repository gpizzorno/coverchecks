#!/usr/bin/env python3
"""Score Omega exactly, by moments, on the configurations in `runs/c19/`, and complete their rows.

python scripts/score_cddawn_arms_omega_exact.py --workers 4

"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

from coverchecks.metrics.stability import seed_agreement_interval


def _load(stem: str) -> Any:
    spec = importlib.util.spec_from_file_location(stem, Path(__file__).parent / f'{stem}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


weight_arms_exact = _load('score_weight_arms_omega_exact')
OMEGA_SUMMARY = ('omega_mean', 'omega_min', 'omega_max', 'omega_se', 'omega_boot_low', 'omega_boot_high')


def main() -> int:
    """Score every sampled arm by moments and complete its row in place."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', type=Path, default=Path('runs/c19'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    sampled = []
    for path in sorted(args.runs_dir.glob('*.json')):
        [row] = json.loads(path.read_text())
        if row.get('omega_mean') is None and row.get('omega_sampled_mean') is not None:
            sampled.append((path, row))
    if not sampled:
        print(f'no sampled arms under {args.runs_dir}. Nothing to complete')
        return 0

    # the cost guard applied by `score_weight_arms_omega_exact.py` to its check arms
    affordable, refused = [], []
    for path, row in sampled:
        _seeds, covers = weight_arms_exact._covers(row)  # noqa: SLF001
        cost = weight_arms_exact._cost(covers)  # noqa: SLF001
        (affordable if cost <= weight_arms_exact.CHECK_COST else refused).append((path, row, cost))
    for path, _row, cost in refused:
        print(
            f'{path.name}: moments unaffordable too (cost {cost:.1e} against the cap {weight_arms_exact.CHECK_COST:.0e}). '
            'The sampled estimate stands'
        )
    sampled = [(path, row) for path, row, _cost in affordable]
    if not sampled:
        return 0
    # serial on purpose: `weight_arms_exact.score` is importlib-loaded and does not pickle into a process pool
    scored = [weight_arms_exact.score((path.name, row)) for path, row in sampled]

    for (path, row), arm in zip(sampled, scored, strict=True):
        summary = seed_agreement_interval(
            [(arm['index'][a], arm['index'][b], pair['omega']) for pair in arm['pairs'] for a, b in [pair['seeds']]],
            len(arm['seeds']),
        )
        exact = {
            'omega_mean': summary.mean,
            'omega_min': summary.minimum,
            'omega_max': summary.maximum,
            'omega_se': summary.jackknife_se,
            'omega_boot_low': summary.low,
            'omega_boot_high': summary.high,
        }
        by_seeds = {tuple(pair['seeds']): pair['omega'] for pair in arm['pairs']}
        if set(by_seeds) != {tuple(pair['seeds']) for pair in row['agreement_pairs']}:
            msg = f'{path.name}: the exact scoring covers other seed pairs than those recorded by the run'
            raise ValueError(msg)
        pairs = [{**pair, 'omega': by_seeds[tuple(pair['seeds'])]} for pair in row['agreement_pairs']]
        completed = {**row, **exact, 'agreement_pairs': pairs, 'omega_method': 'moments'}
        path.write_text(json.dumps([completed], indent=1))
        print(
            f'{path.name}: omega {exact["omega_mean"]:.4f} exact by moments '
            f'(sampled estimate was {row["omega_sampled_mean"]:.4f})'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
