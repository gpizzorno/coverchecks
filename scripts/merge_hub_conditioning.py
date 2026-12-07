#!/usr/bin/env python3
"""Gather the hub-removal configurations in `runs/c6/` into the record files.

python scripts/merge_hub_conditioning.py      # runs/c6_hub_conditioning_r{R}h{H}.json, one per search depth

"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import fmean
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from eval_consensus_weighting import paired_difference
from eval_hub_conditioning import connector_profile
from merge_real_weight_arms import paired_mean_difference

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import load_cover

RUNS = Path('runs')
SOURCE = RUNS / 'c6'
# each depth's file stem and `-r`/`-hr`, shallowest first
DEPTHS: dict[str, tuple[int, int]] = {
    'r3h3': (3, 3),
    'r5h5': (5, 5),
    'r10h10': (10, 10),
    'r10h50': (10, 50),
    'r20h50': (20, 50),
}
RULES = range(1, 7)
BASELINE_RULE = 1
SEEDS = tuple(range(42, 62))
INDICES = ('omega', 'onmi_max')
# each seed's recorded values, averaged over seeds and paired against the baseline
PER_SEED = ('k', 'debris_pct', 'overlap_pct', 'hub_memberships', 'ov_modularity')
# the distance a recomputed mean may sit from the run's rounded summary
TOLERANCE = {
    'k': 0.05,
    'debris_pct': 5e-4,
    'overlap_pct': 5e-3,
    'hub_memberships': 5e-4,
    'stability_omega': 5e-4,
    'stability_onmi_max': 5e-4,
}
# profile fields that must reproduce exactly
PROFILE_EXACT = ('node', 'degree', 'communities_touched', 'n_communities', 'placed_in', 'is_connector')
# the run rounded touch ratios to four places
RATIO_ROUNDING = 5e-5


def _load(depth: str, rule: int) -> dict[str, Any]:
    payload = json.loads((SOURCE / f'enron_hub_conditioning_{depth}_rule{rule}.json').read_text())
    if not payload.get('complete') or payload['rules'] != [rule] or len(payload['hub_conditioning']) != 1:
        msg = f'{depth} rule {rule}: not one complete arm'
        raise ValueError(msg)
    if tuple(payload['seeds']) != SEEDS:
        msg = f'{depth} rule {rule}: seeds {payload["seeds"]}, not {SEEDS[0]}-{SEEDS[-1]}'
        raise ValueError(msg)
    return payload


def _matrix(arm: dict[str, Any], index: str) -> list[list[float]]:
    position = {seed: i for i, seed in enumerate(SEEDS)}
    matrix = [[1.0] * len(SEEDS) for _ in SEEDS]
    for pair in arm['agreement_pairs']:
        i, j = (position[seed] for seed in pair['seeds'])
        matrix[i][j] = matrix[j][i] = float(pair[index])
    if len(arm['agreement_pairs']) != len(SEEDS) * (len(SEEDS) - 1) // 2:
        msg = f'{arm["arm"]}: {len(arm["agreement_pairs"])} pairs, not every pair of {len(SEEDS)} seeds'
        raise ValueError(msg)
    return matrix


def _per_seed(arm: dict[str, Any], key: str) -> list[float]:
    by_seed = {int(row['seed']): float(row[key]) for row in arm['per_seed']}
    return [by_seed[seed] for seed in SEEDS]


def _row(arm: dict[str, Any], rule: int, baseline: dict[str, Any] | None) -> dict[str, Any]:
    """Return one rule's means, agreement, and intervals, and its paired difference from `baseline` unless it is it."""
    row: dict[str, Any] = {'arm': arm['arm'], 'rule': rule, 'n_seeds': len(SEEDS)}
    row.update({key: fmean(_per_seed(arm, key)) for key in PER_SEED})
    for index in INDICES:
        row[f'stability_{index}'] = fmean(float(pair[index]) for pair in arm['agreement_pairs'])
        row[f'stability_{index}_boot_low'] = arm[f'stability_{index}_boot_low']
        row[f'stability_{index}_boot_high'] = arm[f'stability_{index}_boot_high']
    row['stability_omega_estimated'] = arm['stability_omega_estimated']
    for key, tolerance in TOLERANCE.items():
        if abs(row[key] - float(arm[key])) > tolerance:
            msg = f'{arm["arm"]}: {key} recomputes to {row[key]} against the stored {arm[key]}'
            raise ValueError(msg)
    if baseline is not None:
        row['versus_baseline'] = {
            **{index: paired_difference(_matrix(arm, index), _matrix(baseline, index)) for index in INDICES},
            **{
                key: paired_mean_difference(_per_seed(arm, key), _per_seed(baseline, key))
                for key in PER_SEED
                if key != 'hub_memberships'
            },
        }
    row['per_seed'] = arm['per_seed']
    return row


def _profile(payload: dict[str, Any], graph: Any) -> list[dict[str, Any]]:
    """Recompute the connector profile on the baseline's seed-42 cover and check it against the run's."""
    [path] = (SOURCE / f'{payload["_stem"]}_covers').glob('*_s42.json')
    by_name = {str(node): node for node in graph}
    cover = {label: [by_name[str(node)] for node in members] for label, members in load_cover(path).items()}
    stored = payload['profile']
    profile = connector_profile(graph, cover, [by_name[row['node']] for row in stored])
    for new, old in zip(profile, stored, strict=True):
        if (
            any(str(new[key]) != str(old[key]) for key in PROFILE_EXACT)
            or abs(new['touch_ratio'] - old['touch_ratio']) > RATIO_ROUNDING
        ):
            msg = f'{path}: the profile of {old["node"]} does not reproduce'
            raise ValueError(msg)
    return [{**row, 'node': str(row['node'])} for row in profile]


def main() -> int:
    """Write one file per depth, each holding all six rules."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    graph = None
    for depth, (runs, higher_runs) in DEPTHS.items():
        payloads = [_load(depth, rule) for rule in RULES]
        for key in ('dataset', 'options', 'connector'):
            if len({json.dumps(p[key], sort_keys=True) for p in payloads}) != 1:
                msg = f'{depth}: the six rules differ in {key}'
                raise ValueError(msg)
        first = payloads[0]
        if graph is None:
            graph = load_dataset(first['dataset'], Path('data'), first['options'])
        baseline = first['hub_conditioning'][0]
        first['_stem'] = f'enron_hub_conditioning_{depth}_rule{BASELINE_RULE}'
        rows = [
            _row(p['hub_conditioning'][0], rule, None if rule == BASELINE_RULE else baseline)
            for rule, p in zip(RULES, payloads, strict=True)
        ]
        out = RUNS / f'c6_hub_conditioning_{depth}.json'
        out.write_text(
            json.dumps(
                {
                    'campaign': 'C6',
                    'dataset': first['dataset'],
                    'options': first['options'],
                    'connector': first['connector'],
                    'seeds': list(SEEDS),
                    'complete': True,
                    'oslom_runs': runs,
                    'oslom_higher_runs': higher_runs,
                    'depth': f'{runs}/{higher_runs}',
                    'profile': _profile(first, graph),
                    'hub_conditioning': rows,
                    'merged_from': [f'runs/c6/enron_hub_conditioning_{depth}_rule{rule}.json' for rule in RULES],
                },
                indent=1,
            )
        )
        removed = rows[1]['versus_baseline']['omega']
        interval = f'[{removed["low"]:+.3f}, {removed["high"]:+.3f}]'
        print(f'{depth}: hub removed, Omega {removed["difference"]:+.3f} {interval} -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
