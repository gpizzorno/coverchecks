#!/usr/bin/env python3
"""Measure the partition ceiling of each planted graph, and OSLOM's covers collapsed to one membership.

python scripts/eval_partition_ceiling.py --suite lfr-om2 --workers 8     # runs/partition_ceiling.json
python scripts/eval_partition_ceiling.py --suite lfr-om3 --workers 8     # ..._om3.json
python scripts/eval_partition_ceiling.py --suite sbm --workers 8         # ..._sbm.json
python scripts/eval_partition_ceiling.py --suite lfr-om2-replicated --workers 8   # ten realizations

"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import networkx as nx

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.diagnostics import load_sweep_covers
from coverchecks.scoring import _score_against_reference

RANDOM_COLLAPSES = 100
METRICS = ('omega', 'onmi', 'f1')
RULES = ('arc_majority', 'largest', 'smallest')


def _compare_methods() -> Any:
    spec = importlib.util.spec_from_file_location('compare_methods', Path(__file__).parent / 'compare_methods.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def memberships(cover: dict[Any, list[Any]]) -> dict[Any, list[Any]]:
    """Turn community -> members into node -> its communities in label order."""
    placed: dict[Any, list[Any]] = {}
    for community in sorted(cover, key=repr):
        for node in cover[community]:
            placed.setdefault(node, []).append(community)
    return placed


def collapse(cover: dict[Any, list[Any]], choose: Any) -> dict[Any, list[Any]]:
    """Keep each node in one of its communities, `choose(node, communities)` deciding which.

    Returns:
        The collapsed cover, community -> members, with any community left empty dropped.

    """
    kept: dict[Any, list[Any]] = {}
    for node, communities in memberships(cover).items():
        community = communities[0] if len(communities) == 1 else choose(node, communities)
        kept.setdefault(community, []).append(node)
    return kept


def arc_majority(graph: nx.DiGraph, cover: dict[Any, list[Any]]) -> Any:
    """Keep a node in the community receiving most of its arcs: in and out, to the community's other members."""
    members = {community: set(nodes) for community, nodes in cover.items()}

    def choose(node: Any, communities: list[Any]) -> Any:
        neighbours = Counter(list(graph.successors(node)) + list(graph.predecessors(node)))
        arcs = {c: sum(count for other, count in neighbours.items() if other in members[c]) for c in communities}
        return max(communities, key=lambda c: (arcs[c], -communities.index(c)))

    return choose


def by_size(cover: dict[Any, list[Any]], *, largest: bool) -> Any:
    """Keep a node in its largest (or smallest) community. Ties go to the lower label."""
    size = {community: len(nodes) for community, nodes in cover.items()}

    def choose(_node: Any, communities: list[Any]) -> Any:
        sign = 1 if largest else -1
        return max(communities, key=lambda c: (sign * size[c], -communities.index(c)))

    return choose


def uniform(rng: random.Random) -> Any:
    """Keep a node in one of its communities chosen uniformly at random."""

    def choose(_node: Any, communities: list[Any]) -> Any:
        return rng.choice(communities)

    return choose


def ceiling(graph: nx.DiGraph, truth: dict[Any, list[Any]], nodes: list[Any], seed: int) -> dict[str, Any]:
    """Score every collapse rule of the planted cover against the planted cover."""
    rules = {
        'arc_majority': arc_majority(graph, truth),
        'largest': by_size(truth, largest=True),
        'smallest': by_size(truth, largest=False),
    }
    scores = {name: _score_against_reference(collapse(truth, rule), truth, nodes) for name, rule in rules.items()}
    rng = random.Random(seed)
    draws = [_score_against_reference(collapse(truth, uniform(rng)), truth, nodes) for _ in range(RANDOM_COLLAPSES)]
    scores['random_mean'] = {m: statistics.fmean(d[m] for d in draws) for m in METRICS}
    scores['random_best'] = {m: max(d[m] for d in draws) for m in METRICS}
    best = {m: max(scores[name][m] for name in (*RULES, 'random_best')) for m in METRICS}
    return {'rules': scores, 'best': best}


def oslom_collapsed(
    run_dirs: tuple[Path, ...],
    graph: nx.DiGraph,
    truth: dict[Any, list[Any]],
    nodes: list[Any],
) -> dict[str, Any]:
    """Score OSLOM's control-arm covers at every setting of the graph's pooled sweeps, as detected and collapsed."""
    settings: list[dict[str, Any]] = []
    seen: dict[tuple[float, float], Path] = {}
    for run_dir in run_dirs:
        rows = [
            r
            for r in csv.DictReader((run_dir / 'results.csv').open())
            if "'werw': 'none'" in r.get('werw_arm', "'werw': 'none'")
        ]
        for row in rows:
            key = (float(row['threshold']), float(row['coverage']))
            if key in seen:
                msg = f'OSLOM setting {key} ran in both {seen[key]} and {run_dir}'
                raise ValueError(msg)
            seen[key] = run_dir
            covers = load_sweep_covers(cover_file(run_dir, row['combination_id']), nodes)
            detected, collapsed = [], []
            for cover in covers:
                detected.append(_score_against_reference(cover, truth, nodes))
                collapsed.append(_score_against_reference(collapse(cover, arc_majority(graph, cover)), truth, nodes))
            settings.append(
                {
                    'threshold': key[0],
                    'coverage': key[1],
                    'detected': {m: statistics.fmean(s[m] for s in detected) for m in METRICS},
                    'collapsed': {m: statistics.fmean(s[m] for s in collapsed) for m in METRICS},
                    'sweep_gt_omega_mean': float(row['gt_omega_mean']),
                },
            )
    selected = max(settings, key=lambda s: s['detected']['omega'])
    reselected = max(settings, key=lambda s: s['collapsed']['omega'])
    return {'selected': selected, 'reselected': reselected, 'settings': settings}


def leiden_matched(source: list[dict[str, Any]] | tuple[str, ...], stem: str) -> dict[str, float]:
    """Score Leiden at the resolution selected on Omega by the matched protocol, with its other two scores there.

    Arguments:
        source: the one-seed flat file's rows, or the paths of the graph's five-seed sweeps.
        stem: the graph.

    """
    if isinstance(source, tuple):
        rows = [row for path in source for row in csv.DictReader((Path(path) / 'results.csv').open())]
        means = {float(row['resolution']): {m: float(row[f'gt_{m}_mean']) for m in METRICS} for row in rows}
        if len(means) != len(rows):
            msg = f'{stem}: a Leiden resolution ran in two of {source}'
            raise ValueError(msg)
    else:
        by_resolution: dict[float, list[dict[str, Any]]] = {}
        for row in source:
            if row['stem'] == stem:
                by_resolution.setdefault(float(row['resolution']), []).append(row)
        means = {
            res: {m: statistics.fmean(float(r[f'gt_{m}']) for r in rows) for m in METRICS}
            for res, rows in by_resolution.items()
        }
    best = max(means, key=lambda res: means[res]['omega'])
    return {**means[best], 'resolution': best}


def measure(task: tuple[tuple[str, ...], str, list[dict[str, Any]] | tuple[str, ...], int]) -> dict[str, Any]:
    """Measure one graph: its ceiling, OSLOM detected and collapsed over its pooled sweeps, and Leiden."""
    oslom_dirs, data_dir, leiden_rows, seed = task
    manifest = json.loads((Path(oslom_dirs[0]) / 'manifest.json').read_text())
    graph = cast('nx.DiGraph', load_dataset(manifest['dataset'], data_dir, {}))
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    nodes = sorted(graph.nodes())
    stem = manifest['graph_label']
    held = [len(c) for c in memberships(truth).values()]
    return {
        'stem': stem,
        'planted_overlap': 100.0 * sum(1 for h in held if h > 1) / len(nodes),
        'planted_memberships': statistics.fmean(held),
        'ceiling': ceiling(graph, truth, nodes, seed),
        'oslom': oslom_collapsed(tuple(Path(d) for d in oslom_dirs), graph, truth, nodes),
        'leiden': leiden_matched(leiden_rows, stem),
    }


def _stem(run_dir: Path) -> str:
    return json.loads((run_dir / 'manifest.json').read_text())['graph_label']


def main() -> int:
    """Measure every graph of one planted suite."""
    cm = _compare_methods()
    # the base suites read Leiden from the one-seed flat files; the replicated suites from the five-seed sweeps
    usable = [name for name, spec in cm.SUITES.items() if spec['flat'] or name.endswith('-replicated')]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--suite', choices=usable, default='lfr-om2')
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42, help='for the random collapses')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    suite = cm.SUITES[args.suite]
    out = args.out or args.runs_dir / suite['out'].replace('method_comparison', 'partition_ceiling')
    # every sweep of a graph, for both methods
    oslom: dict[str, list[str]] = {}
    for d in cm._run_dirs(args.runs_dir, suite['sweep']['OSLOM']):  # noqa: SLF001
        oslom.setdefault(_stem(d), []).append(str(d))
    if suite['flat']:
        [leiden_file] = [name for name, method in suite['flat'].items() if method == 'Leiden']
        leiden_rows = json.loads((args.runs_dir / leiden_file).read_text())
        tasks = [(tuple(dirs), args.data_dir, leiden_rows, args.seed) for dirs in oslom.values()]
    else:
        leiden: dict[str, list[str]] = {}
        for d in cm._run_dirs(args.runs_dir, suite['sweep']['Leiden']):  # noqa: SLF001
            leiden.setdefault(_stem(d), []).append(str(d))
        missing = [stem for stem in oslom if stem not in leiden]
        if missing:
            msg = f'{len(missing)} graphs have no Leiden sweep, e.g. {missing[0]}'
            raise SystemExit(msg)
        tasks = [(tuple(dirs), args.data_dir, tuple(leiden[stem]), args.seed) for stem, dirs in oslom.items()]
    print(f'{args.suite}: {len(tasks)} graphs, {args.workers} workers', flush=True)
    prefetch(d for dirs in oslom.values() for d in dirs)  # one pass per cover archive
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        graphs = []
        for record in pool.map(measure, tasks):
            graphs.append(record)
            o, c, lei = (
                record['oslom']['selected']['detected']['omega'],
                record['oslom']['selected']['collapsed']['omega'],
                record['leiden']['omega'],
            )
            print(
                f'  {record["stem"]:<26} ceiling {record["ceiling"]["best"]["omega"]:.4f}  OSLOM {o:.4f}  '
                f'collapsed {c:.4f}  Leiden {lei:.4f}',
                flush=True,
            )
    for record in graphs:
        record['mu'] = cm._mu(record['stem'])  # noqa: SLF001
    payload = {
        'suite': args.suite,
        'random_collapses': RANDOM_COLLAPSES,
        'seed': args.seed,
        'rules': list(RULES),
        'graphs': sorted(graphs, key=lambda r: (r['mu'], r['planted_overlap'], r['stem'])),
    }
    out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'Wrote {len(graphs)} graphs to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
