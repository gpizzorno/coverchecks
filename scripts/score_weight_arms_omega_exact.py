#!/usr/bin/env python3
"""Score Omega exactly on the deposit's `runs/c3/` configurations that sampled it, and check the method on each enumerated one.

    python scripts/score_weight_arms_omega_exact.py --workers 8     # runs/c3_omega_exact.json (~10 min)
    python scripts/merge_real_weight_arms.py                         # then the merged files carry the exact values

The `runs/c3/` arms score stability by enumerating node pairs, which costs memory quadratic in community size.
On 11 arms, all SLPA on the two Enron graphs, the largest communities hold up to 44,599 nodes and
enumeration would need 27 to 352 GiB, so those runs record an estimate from two million sampled pairs instead
(`omega_sampled_*`). `coverchecks.metrics.omega_index.omega_terms_by_moments` computes the same two terms
from each node's memberships, at a cost independent of community size, in integer arithmetic. This script
scores every seed pair of those 11 arms that way and summarizes each arm exactly like the runs' summary of their
enumerated arms (`seed_agreement_interval`), so the merge can treat them alike.

The enumerated arms are re-scored by moments too, pair by pair, against the recorded value. Both
must be identical.

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from coverchecks.diagnostics import load_cover
from coverchecks.metrics.covers import node_universe
from coverchecks.metrics.omega_index import omega_index_by_moments
from coverchecks.metrics.stability import seed_agreement_interval

SOURCE = Path('runs/c3')
OUT = Path('runs/c3_omega_exact.json')
# above this, an enumerated arm is not re-scored for the check
CHECK_COST = 5_000_000


def _cost(covers: list[dict[Any, list[Any]]]) -> int:
    """Return the moments' work on an arm's covers: each node's 4^memberships, summed, for the costliest cover."""
    worst = 0
    for cover in covers:
        held: dict[Any, int] = {}
        for members in cover.values():
            for node in set(members):
                held[node] = held.get(node, 0) + 1
        worst = max(worst, sum(4**m for m in held.values()))
    return worst


def _covers(row: dict[str, Any]) -> tuple[list[int], list[dict[Any, list[Any]]]]:
    """Return an arm's kept covers in seed order, with the seeds."""
    by_seed = {int(json.loads(path.read_text())['seed']): path for path in Path(row['covers_dir']).glob('*.json')}
    seeds = sorted(by_seed)
    return seeds, [load_cover(by_seed[seed]) for seed in seeds]


def score(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Score every recorded seed pair of one arm by moments, over the node universe used by the runs' exact path."""
    name, row = task
    seeds, covers = _covers(row)
    sampled = 'omega_mean' not in row
    cost = _cost(covers)
    if not sampled and cost > CHECK_COST:
        return {'file': name, 'sampled': False, 'skipped': cost}
    recorded = row['agreement_pairs']
    if {seed for pair in recorded for seed in pair['seeds']} != set(seeds) or len(recorded) != len(seeds) * (
        len(seeds) - 1
    ) // 2:
        msg = f'{name}: the covers on disk ({len(seeds)} seeds) are not the ones used to score the row'
        raise ValueError(msg)
    # `pairwise_agreements`, the runs' exact path: the union of every cover's nodes
    nodes = node_universe(*covers)
    index = {seed: i for i, seed in enumerate(seeds)}
    pairs = []
    for pair in recorded:
        i, j = (index[seed] for seed in pair['seeds'])
        pairs.append(
            {
                'seeds': pair['seeds'],
                'omega': omega_index_by_moments(covers[i], covers[j], nodes),
                'recorded': pair.get('omega'),
            },
        )
    return {
        'file': name,
        'graph': row['graph'],
        'method': row['method'],
        'arm': row['arm'],
        'sampled': sampled,
        'cost': cost,
        'n_nodes': len(nodes),
        'seeds': seeds,
        'pairs': pairs,
        'index': {seed: i for i, seed in enumerate(seeds)},
    }


def _arms() -> list[tuple[str, dict[str, Any]]]:
    found = []
    for path in sorted(SOURCE.glob('*.json')):
        rows = json.loads(path.read_text())
        found += [
            (path.name, row)
            for row in (rows if isinstance(rows, list) else [rows])
            if row.get('omega_mean') is not None or row.get('omega_sampled_mean') is not None
        ]
    return found


def main() -> int:
    """Score the sampled arms, check the enumerated ones, and write both."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    arms = _arms()
    scored = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score, arm) for arm in arms]
        for future in as_completed(futures):
            scored.append(future.result())
            print(f'  {scored[-1]["file"]}: {"skipped" if "skipped" in scored[-1] else "scored"}', flush=True)
    scored.sort(key=lambda arm: arm['file'])
    skipped = [{'file': arm['file'], 'cost': arm['skipped']} for arm in scored if 'skipped' in arm]
    scored = [arm for arm in scored if 'skipped' not in arm]
    exact, checked = [], []
    for arm in scored:
        if not arm['sampled']:
            checked += [pair['omega'] == pair['recorded'] for pair in arm['pairs']]
            continue
        summary = seed_agreement_interval(
            [(arm['index'][a], arm['index'][b], pair['omega']) for pair in arm['pairs'] for a, b in [pair['seeds']]],
            len(arm['seeds']),
        )
        exact.append(
            {
                **{key: arm[key] for key in ('file', 'graph', 'method', 'arm', 'n_nodes', 'seeds')},
                'omega_mean': summary.mean,
                'omega_min': summary.minimum,
                'omega_max': summary.maximum,
                'omega_se': summary.jackknife_se,
                'omega_boot_low': summary.low,
                'omega_boot_high': summary.high,
                'pairs': [{'seeds': pair['seeds'], 'omega': pair['omega']} for pair in arm['pairs']],
            },
        )
    payload = {
        'arms': exact,
        'checked': {
            'arms': sum(not arm['sampled'] for arm in scored),
            'pairs': len(checked),
            'identical': sum(checked),
            'cost_limit': CHECK_COST,
            'skipped': skipped,
        },
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(
        f'{len(exact)} sampled arms scored exactly. '
        f'{payload["checked"]["identical"]} of {len(checked)} enumerated pairs reproduced to the last bit '
        f'({payload["checked"]["arms"]} arms); wrote {args.out}',
    )
    return 0 if all(checked) else 1


if __name__ == '__main__':
    raise SystemExit(main())
