#!/usr/bin/env python3
"""Score seed-to-seed ARI under several collapse rules, beside Omega, on the retained covers.

python scripts/eval_collapse_rules.py --workers 10          # runs/collapse_rules.json
python scripts/eval_collapse_rules.py --workers 10 --replicated    # ten realisations

"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from sklearn.metrics import adjusted_rand_score

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_dataset
from coverchecks.metrics.covers import nodes_to_comms_dict

RANDOM_DRAWS = 20
RULES = ('first', 'largest', 'arc_majority', 'random')


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f'{name}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CEILING = _load('eval_partition_ceiling')
COMPARE = _load('compare_methods')


def labels(node_to_comms: dict[Any, list[Any]], nodes: list[Any], choose: Any) -> list[Any]:
    """Return one label per graph node: the community `choose` keeps, or the node itself if it is unplaced."""
    out = []
    for node in nodes:
        communities = node_to_comms.get(node) or []
        if not communities:
            out.append(('unplaced', node))
        elif len(communities) == 1:
            out.append(communities[0])
        else:
            out.append(choose(node, list(communities)))
    return out


def seed_ari(seeds: list[dict[Any, list[Any]]], graph: Any, nodes: list[Any], seed: int) -> dict[str, float]:
    """Mean pairwise ARI over the seeds' covers under each collapse rule."""
    vectors: dict[str, list[list[Any]]] = {rule: [] for rule in ('first', 'largest', 'arc_majority')}
    random_vectors: list[list[list[Any]]] = [[] for _ in range(RANDOM_DRAWS)]
    rng = random.Random(seed)
    for node_to_comms in seeds:
        cover = nodes_to_comms_dict(node_to_comms)
        vectors['first'].append(labels(node_to_comms, nodes, lambda _n, comms: comms[0]))
        vectors['largest'].append(labels(node_to_comms, nodes, CEILING.by_size(cover, largest=True)))
        vectors['arc_majority'].append(labels(node_to_comms, nodes, CEILING.arc_majority(graph, cover)))
        for draw in random_vectors:
            draw.append(labels(node_to_comms, nodes, CEILING.uniform(rng)))

    def mean_ari(vecs: list[list[Any]]) -> float:
        encoded = [[str(v) for v in vec] for vec in vecs]
        return statistics.fmean(adjusted_rand_score(a, b) for a, b in itertools.combinations(encoded, 2))

    out = {rule: mean_ari(vecs) for rule, vecs in vectors.items()}
    out['random'] = statistics.fmean(mean_ari(draw) for draw in random_vectors)
    return out


def measure(task: tuple[str, str, str, int]) -> list[dict[str, Any]]:
    """Score every control-arm setting of one sweep directory."""
    run_dir, method, data_dir, seed = task
    manifest = json.loads((Path(run_dir) / 'manifest.json').read_text())
    graph = load_dataset(manifest['dataset'], data_dir, {})
    nodes = sorted(graph.nodes())
    rows = []
    for row in csv.DictReader((Path(run_dir) / 'results.csv').open()):
        if "'werw': 'none'" not in row.get('werw_arm', "'werw': 'none'"):
            continue
        seeds = [
            {int(n): c for n, c in s.items()}
            for s in json.loads(cover_file(run_dir, row['combination_id']).read_text())
        ]
        rows.append(
            {
                'method': method,
                'stem': manifest['graph_label'],
                'combination_id': row['combination_id'],
                'mu': COMPARE._mu(manifest['graph_label']),  # noqa: SLF001
                'planted_overlap': float(row['gt_overlap_pct']),
                'detected_overlap_pct': float(row['detected_overlap_pct']),
                # the replicate sweeps record no ARI
                'omega': float(row['omega_mean']),
                'harness_ari': float(row['ari_mean']) if row.get('ari_mean') else None,
                'ari': seed_ari(seeds, graph, nodes, seed),
            },
        )
    return rows


def main() -> int:
    """Score every SLPA and OSLOM setting of the om=2 LFR suite."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--replicated', action='store_true', help='every realisation of the suite')
    args = parser.parse_args()
    args.out = args.out or Path('runs') / (
        'collapse_rules_replicated.json' if args.replicated else 'collapse_rules.json'
    )
    sweep = COMPARE.SUITES['lfr-om2-replicated' if args.replicated else 'lfr-om2']['sweep']
    tasks = [
        (str(d), method, args.data_dir, args.seed)
        for method in ('SLPA', 'OSLOM')
        for d in COMPARE._run_dirs(args.runs_dir, sweep[method])  # noqa: SLF001
    ]
    prefetch(task[0] for task in tasks)  # one pass per archive
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cells = [cell for rows in pool.map(measure, tasks) for cell in rows]
    payload = {'rules': list(RULES), 'random_draws': RANDOM_DRAWS, 'seed': args.seed, 'cells': cells}
    args.out.write_text(json.dumps(payload, indent=None, separators=(',', ':')) + '\n')
    print(f'Wrote {len(cells)} cells to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
