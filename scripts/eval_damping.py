#!/usr/bin/env python3
"""Locate what the damping of Nicosia's null term actually governs.

python scripts/eval_damping.py --out runs/damping.json

"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.overlapping_modularity import modularity_ov

SUITE = Path('data/lfr-benchmarks')

# largest tolerable departure from the identity above
IDENTITY_TOLERANCE = 1e-9


def _ladders() -> Any:
    """Load the validation script's ladders rather than reimplementing them."""
    spec = importlib.util.spec_from_file_location('qv', Path(__file__).parent / 'validate_quality_measures.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _nulls(graph: nx.DiGraph, cover: dict[Any, list[Any]]) -> tuple[float, float]:
    """Return Newman's null term and Nicosia's damped one, both divided by `m`, on a partition."""
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    out_degree = dict(graph.out_degree())
    in_degree = dict(graph.in_degree())

    newman = damped = 0.0
    for members in cover.values():
        member_set = set(members)
        k_out = sum(out_degree[v] for v in member_set)
        k_in = sum(in_degree[v] for v in member_set)
        share = len(member_set) / n_nodes
        newman += k_out * k_in / n_edges
        damped += share * share * k_out * k_in / n_edges
    return newman / n_edges, damped / n_edges


def _internal_fraction(graph: nx.DiGraph, cover: dict[Any, list[Any]]) -> float:
    """Return the share of edges with both endpoints in one community."""
    inside = 0
    for members in cover.values():
        member_set = set(members)
        inside += sum(1 for u in member_set for v in graph.successors(u) if v in member_set)
    return inside / graph.number_of_edges()


def measure(stem: str, qv: Any) -> dict[str, Any]:
    """Walk one graph's merge ladder, recording both measures and both null terms."""
    benchmark = load_lfr(SUITE / f'{stem}.json.gz')
    graph, truth = benchmark.graph, benchmark.ground_truth

    rungs = []
    for cover in [truth, *qv.merge_ladder(truth, len(truth) - 1)]:
        q_ov = modularity_ov(graph, cover)
        q_d = directed_modularity(graph, cover)
        newman, damped = _nulls(graph, cover)
        gap = abs((q_ov - q_d) - (newman - damped))
        if gap > IDENTITY_TOLERANCE:
            msg = (
                f'{stem}: at k={len(cover)} the difference between Q_ov and Q_d departs from '
                f'the damping identity by {gap:.3e}. On a partition the two measures differ '
                'in nothing but the damping, so this cannot happen.'
            )
            raise ValueError(msg)
        rungs.append(
            {
                'k': len(cover),
                'Q_ov': q_ov,
                'Q_d': q_d,
                'newman_null': newman,
                'damped_null': damped,
                'null_ratio': damped / newman if newman else float('nan'),
                'internal_fraction': _internal_fraction(graph, cover),
            },
        )
    return {'stem': stem, 'true_k': len(truth), 'n_nodes': graph.number_of_nodes(), 'rungs': rungs}


def _peak(rungs: list[dict[str, Any]], measure_name: str) -> dict[str, Any]:
    """Return the rung at which a measure is maximised, and the damping in force there."""
    best = max(rungs, key=lambda r: r[measure_name])
    return {'k': best['k'], 'value': best[measure_name], 'null_ratio': best['null_ratio']}


def main() -> int:
    """Walk the partition graphs and write the records."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--pattern',
        default='lfr_mu*_on0_om2',
        help='the partition subset, where Q_d and Q_ov are both well defined',
    )
    parser.add_argument('--out', type=Path, default=Path('runs/damping.json'))
    args = parser.parse_args()

    stems = sorted(p.name.removesuffix('.json.gz') for p in SUITE.glob(f'{args.pattern}.json.gz'))
    if not stems:
        msg = f'no benchmark graphs match {args.pattern} in {SUITE}'
        raise FileNotFoundError(msg)

    qv = _ladders()
    graphs = []
    for stem in stems:
        record = measure(stem, qv)
        record['peak_Q_ov'] = _peak(record['rungs'], 'Q_ov')
        record['peak_Q_d'] = _peak(record['rungs'], 'Q_d')
        record['truth_null_ratio'] = record['rungs'][0]['null_ratio']
        graphs.append(record)
        print(
            f'  {stem:<22} true_k={record["true_k"]:3d}  '
            f'Q_ov peaks at k={record["peak_Q_ov"]["k"]:<3d} '
            f'(damping {record["peak_Q_ov"]["null_ratio"]:.3f})   '
            f'Q_d peaks at k={record["peak_Q_d"]["k"]}',
            flush=True,
        )

    payload = {
        'identity': 'Q_ov - Q_d = (1/m) sum_C (1 - abar_C^2) kappa_C^out kappa_C^in / m',
        'identity_tolerance': IDENTITY_TOLERANCE,
        'graphs': graphs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))

    ov = [g['peak_Q_ov']['k'] for g in graphs]
    qd = [g['peak_Q_d']['k'] for g in graphs]
    truth = [g['true_k'] for g in graphs]
    print()
    print(f'{len(graphs)} partition graphs, planted k={sorted(set(truth))}')
    print(f'  Q_ov peaks at k in {min(ov)}..{max(ov)}   Q_d peaks at k in {min(qd)}..{max(qd)}')
    print(
        f'  damping at the truth {min(g["truth_null_ratio"] for g in graphs):.2e}'
        f'..{max(g["truth_null_ratio"] for g in graphs):.2e}; '
        f"at Q_ov's peak {min(g['peak_Q_ov']['null_ratio'] for g in graphs):.3f}"
        f'..{max(g["peak_Q_ov"]["null_ratio"] for g in graphs):.3f}',
    )
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
