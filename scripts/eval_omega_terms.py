#!/usr/bin/env python3
"""Split Omega into its two terms on the method comparison's covers, and measure the planted covers' statistics.

python scripts/eval_omega_terms.py --workers 8          # runs/omega_terms.json
python scripts/eval_omega_terms.py --workers 8 --replicated   # ten realizations

"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.diagnostics import load_sweep_covers
from coverchecks.metrics.omega_index import omega_terms

# the suites scored
SUITES = {
    'lfr-om2': ('lfr_leiden_baseline.json', 'lfr_leiden_baseline_covers'),
    'lfr-om3': ('om3_leiden_baseline.json', 'om3_leiden_baseline_covers'),
}


def _compare_methods() -> Any:
    spec = importlib.util.spec_from_file_location('compare_methods', Path(__file__).parent / 'compare_methods.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planted_statistics(graph: Any, truth: dict[Any, list[Any]]) -> dict[str, float]:
    """Measure the planted cover's own shape: pair sharing, size, resemblance, cohesion, double sharing."""
    nodes = list(graph.nodes())
    n = len(nodes)
    member_of: dict[Any, set[Any]] = {}
    for community, members in truth.items():
        for node in members:
            member_of.setdefault(node, set()).add(community)
    sharing_pairs = set()
    for members in truth.values():
        sharing_pairs.update(itertools.combinations(sorted(members, key=repr), 2))
    sets = [set(m) for m in truth.values()]
    jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
    internal_share, degree_share, second = [], [], []
    internal_arcs = double = 0
    for members in sets:
        own = [(u, v) for u, v in graph.edges(members) if v in members]
        arcs = len(own)
        incident = sum(graph.in_degree(v) + graph.out_degree(v) for v in members)
        internal_share.append(2 * arcs / incident if incident else 0.0)
        degree_share.append(arcs / incident if incident else 0.0)
        if own:
            second.append(sum(1 for u, v in own if len(member_of[u] & member_of[v]) > 1) / arcs)
    for u, v in graph.edges():
        shared = member_of.get(u, set()) & member_of.get(v, set())
        if shared:
            internal_arcs += 1
            double += len(shared) > 1
    return {
        'communities': len(truth),
        'pair_share': len(sharing_pairs) / (n * (n - 1) / 2),
        'community_share': statistics.fmean(len(m) / n for m in sets),
        'mean_jaccard': statistics.fmean(jaccard) if jaccard else 0.0,
        # internal arcs as a share of the members' incident degree (each arc counted at both ends)
        'internal_share': statistics.fmean(internal_share),
        'internal_arcs_over_degree': statistics.fmean(degree_share),
        'second_shared_share': double / internal_arcs if internal_arcs else 0.0,
        'second_shared_per_community': statistics.fmean(second) if second else 0.0,
    }


def _terms(covers: list[dict[Any, list[Any]]], truth: dict[Any, list[Any]], nodes: list[Any]) -> dict[str, float]:
    terms = [omega_terms(cover, truth, nodes) for cover in covers]
    observed = statistics.fmean(o for o, _ in terms)
    expected = statistics.fmean(e for _, e in terms)
    omega = statistics.fmean((o - e) / (1 - e) for o, e in terms)
    return {'observed': observed, 'expected': expected, 'omega': omega}


def measure(task: tuple[str, str, str, str, str]) -> dict[str, Any]:
    """Measure one graph: its planted statistics and Omega's terms for both methods' selected covers."""
    run_dir, leiden_file, leiden_dir, runs, data_dir = task
    manifest = json.loads((Path(run_dir) / 'manifest.json').read_text())
    stem = manifest['graph_label']
    graph = load_dataset(manifest['dataset'], data_dir, {})
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    nodes = sorted(graph.nodes())
    rows = [
        r
        for r in csv.DictReader((Path(run_dir) / 'results.csv').open())
        if "'werw': 'none'" in r.get('werw_arm', "'werw': 'none'")
    ]
    best = max(rows, key=lambda r: float(r['gt_omega_mean']))
    oslom = load_sweep_covers(cover_file(run_dir, best['combination_id']), nodes)
    flat = [r for r in json.loads((Path(runs) / leiden_file).read_text()) if r['stem'] == stem]
    chosen = max(flat, key=lambda r: float(r['gt_omega']))
    leiden = {
        int(c): m
        for c, m in json.loads(
            (Path(runs) / leiden_dir / stem / f'{chosen["combination_id"]}.json').read_text(),
        ).items()
    }
    return {
        'stem': stem,
        'planted': planted_statistics(graph, truth),
        'oslom': {**_terms(oslom, truth, nodes), 'sweep_gt_omega_mean': float(best['gt_omega_mean'])},
        'leiden': {**_terms([leiden], truth, nodes), 'published_gt_omega': float(chosen['gt_omega'])},
    }


def _selected_seeds(run_dirs: tuple[Path, ...], nodes: list[Any]) -> tuple[list[dict[Any, list[Any]]], float]:
    """Every seed's cover at the setting selected by the matched protocol over all the graph's sweeps, and its score."""
    best, run_dir = _compare_methods().selected_row(run_dirs)
    return load_sweep_covers(cover_file(run_dir, best['combination_id']), nodes), float(best['gt_omega_mean'])


def measure_replicated(task: tuple[tuple[Path, ...], tuple[Path, ...], str]) -> dict[str, Any]:
    """Measure one graph like :func:`measure`, with the partitioner's five seeds from its sweeps (`pext_` too)."""
    run_dir, leiden_dir, data_dir = task
    manifest = json.loads((run_dir[0] / 'manifest.json').read_text())
    graph = load_dataset(manifest['dataset'], data_dir, {})
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    nodes = sorted(graph.nodes())
    oslom, oslom_score = _selected_seeds(run_dir, nodes)
    leiden, leiden_score = _selected_seeds(leiden_dir, nodes)
    return {
        'stem': manifest['graph_label'],
        'planted': planted_statistics(graph, truth),
        'oslom': {**_terms(oslom, truth, nodes), 'sweep_gt_omega_mean': oslom_score},
        'leiden': {**_terms(leiden, truth, nodes), 'sweep_gt_omega_mean': leiden_score},
    }


def main() -> int:
    """Measure every graph of both suites."""
    cm = _compare_methods()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', default='runs')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--replicated', action='store_true', help='every realization, the partitioner at five seeds')
    args = parser.parse_args()
    args.out = args.out or Path('runs') / ('omega_terms_replicated.json' if args.replicated else 'omega_terms.json')
    payload: dict[str, Any] = {'suites': {}}
    for suite, (leiden_file, leiden_dir) in SUITES.items():
        if args.replicated:
            sweeps = cm.SUITES[f'{suite}-replicated']['sweep']
            stems = {method: cm.by_graph(Path(args.runs_dir), sweeps[method]) for method in ('OSLOM', 'Leiden')}
            work, tasks = (
                measure_replicated,
                [(stems['OSLOM'][s], stems['Leiden'][s], args.data_dir) for s in sorted(stems['OSLOM'])],
            )
        else:
            run_dirs = cm._run_dirs(Path(args.runs_dir), cm.SUITES[suite]['sweep']['OSLOM'])  # noqa: SLF001
            work, tasks = measure, [(str(d), leiden_file, leiden_dir, args.runs_dir, args.data_dir) for d in run_dirs]
        # one pass per cover archive
        prefetch(d for task in tasks for d in (task[0] if args.replicated else (task[0],)))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            graphs = list(pool.map(work, tasks))
        for graph in graphs:
            graph['mu'] = cm._mu(graph['stem'])  # noqa: SLF001
            graph['planted_overlap'] = float(re.search(r'on(\d+)', graph['stem']).group(1)) / 10  # ty: ignore[missing-union-attribute]
        payload['suites'][suite] = sorted(graphs, key=lambda g: (g['mu'], g['planted_overlap']))
        print(f'{suite}: {len(graphs)} graphs', flush=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
