#!/usr/bin/env python3
"""Run Chen, Kuzmin, and Szymanski's overlapping modularity density through the validation ladders.

python scripts/eval_qds_ladders.py                   # runs/qds_ladders.json

"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks import SBM_DIR
from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.benchmarks.sbm import load_sbm
from coverchecks.metrics.overlapping_modularity_density import modularity_density_ov
from coverchecks.validation import NOISE_LEVELS, SPLIT_STEPS, assert_conserved, merge_ladder, noise_ladder, split_ladder

SUITE = Path('data/lfr-benchmarks')

# the structural split is walked far past the default eight rungs
STRUCTURAL_STEPS = 120

# agreement demanded between the package and the literal transcription
ORACLE_TOLERANCE = 1e-12


def literal_qds_ov(graph: nx.Graph, cover: dict[Any, list[Any]]) -> float:
    """Eq. (19), literal double loops, f the product, crisp coefficients 1/O_i (Eq. 6)."""
    n_edges = graph.number_of_edges()
    memberships: dict[Any, int] = {}
    for members in cover.values():
        for node in set(members):
            memberships[node] = memberships.get(node, 0) + 1

    def a(node: Any) -> float:
        return 1.0 / memberships[node]

    def adj(i: Any, j: Any) -> float:
        return 1.0 if graph.has_edge(i, j) else 0.0

    sets = {c: sorted(set(members), key=repr) for c, members in cover.items()}
    e_in = {c: 0.5 * sum(a(i) * a(j) * adj(i, j) for i in members for j in members) for c, members in sets.items()}
    e_pair = {
        (c, c2): sum(a(i) * a(j) * adj(i, j) for i in members for j in others)
        for c, members in sets.items()
        for c2, others in sets.items()
        if c != c2
    }
    total = 0.0
    for c, members in sets.items():
        pairs = sum(a(i) * a(j) for i in members for j in members if i != j)
        density = 2 * e_in[c] / pairs if pairs else 0.0
        out = sum(e_pair[c, c2] for c2 in sets if c2 != c)
        total += (e_in[c] / n_edges) * density
        total -= ((2 * e_in[c] + out) / (2 * n_edges) * density) ** 2
        for c2, others in sets.items():
            if c2 == c:
                continue
            pair_pairs = sum(a(i) * a(j) for i in members for j in others)
            total -= (e_pair[c, c2] / (2 * n_edges)) * (e_pair[c, c2] / pair_pairs)
    return total


def literal_qds(graph: nx.Graph, partition: dict[Any, list[Any]]) -> float:
    """Eq. (18), the disjoint modularity density, written without belonging coefficients."""
    n_edges = graph.number_of_edges()
    sets = {c: set(members) for c, members in partition.items()}
    total = 0.0
    for members in sets.values():
        inside = sum(1 for u, v in combinations(sorted(members, key=repr), 2) if graph.has_edge(u, v))
        out = sum(1 for u in members for v in graph[u] if v not in members)
        density = 2 * inside / (len(members) * (len(members) - 1)) if len(members) > 1 else 0.0
        total += (inside / n_edges) * density
        total -= ((2 * inside + out) / (2 * n_edges) * density) ** 2
        for others in sets.values():
            if others is members:
                continue
            between = sum(1 for u in members for v in graph[u] if v in others)
            total -= (between / (2 * n_edges)) * (between / (len(members) * len(others)))
    return total


def oracle(real_covers: list[tuple[str, nx.DiGraph, dict[Any, list[Any]]]]) -> dict[str, Any]:
    """Check the package against the literal equations."""
    checks: dict[str, float] = {}

    def check(name: str, got: float, expected: float) -> None:
        checks[name] = abs(got - expected)
        if not math.isclose(got, expected, rel_tol=0.0, abs_tol=ORACLE_TOLERANCE):
            msg = f'oracle check {name!r} failed: {got!r} against {expected!r}'
            raise SystemExit(msg)

    karate = nx.karate_club_graph()
    partition = dict(enumerate(map(list, nx.community.louvain_communities(karate, seed=1))))
    check('partition reduces to Eq. 18', modularity_density_ov(karate, partition), literal_qds(karate, partition))
    check('partition matches Eq. 19', modularity_density_ov(karate, partition), literal_qds_ov(karate, partition))

    toy = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (2, 4)])
    toy_cover = {0: [0, 1, 2], 1: [2, 3, 4]}
    check('overlapping toy matches Eq. 19', modularity_density_ov(toy, toy_cover), literal_qds_ov(toy, toy_cover))

    random_graph = nx.gnp_random_graph(30, 0.2, seed=7)
    check(
        'singletons score -1',
        modularity_density_ov(random_graph, {i: [n] for i, n in enumerate(random_graph)}),
        -1.0,
    )
    n, m = random_graph.number_of_nodes(), random_graph.number_of_edges()
    density = 2 * m / (n * (n - 1))
    check(
        'one community scores d(1-d)',
        modularity_density_ov(random_graph, {0: list(random_graph)}),
        density - density**2,
    )

    for stem, graph, truth in real_covers:
        check(
            f'{stem} planted cover matches Eq. 19',
            modularity_density_ov(graph, truth),
            literal_qds_ov(graph.to_undirected(), truth),
        )
    return {
        'tolerance': ORACLE_TOLERANCE,
        'checks': len(checks),
        'largest_difference': max(checks.values()),
        'passed': True,
    }


def evaluate(
    stem: str,
    family: str,
    entry: dict[str, Any],
    graph: nx.DiGraph,
    truth: dict[Any, list[Any]],
) -> dict[str, Any]:
    """Score the full protocol on one graph, the structural split at depth."""
    nodes = sorted(graph.nodes())
    merge = merge_ladder(truth, len(truth) - 1)
    split = split_ladder(truth, SPLIT_STEPS, seed=42)
    structural = split_ladder(truth, STRUCTURAL_STEPS, seed=42, rule='structural', graph=graph)
    noise = {level: noise_ladder(truth, nodes, level, seed=42) for level in NOISE_LEVELS}
    assert_conserved(stem, 'merge', merge, truth)
    assert_conserved(stem, 'split', split, truth)
    assert_conserved(stem, 'split_structural', structural, truth)
    assert_conserved(stem, 'noise', list(noise.values()), truth)

    def score(cover: dict[Any, list[Any]]) -> float:
        return modularity_density_ov(graph, cover)

    single = score({0: nodes})
    record = {
        'stem': stem,
        'family': family,
        'true_k': len(truth),
        'truth_is_partition': sum(len(m) for m in truth.values()) == len({n for m in truth.values() for n in m}),
        'requested_mu': entry.get('requested_mu'),
        'overlap_pct': entry.get('overlap_pct'),
        'truth': {'Q_ds_ov': score(truth)},
        'degenerate': {
            'single': {'Q_ds_ov': single},
            'singletons': {'Q_ds_ov': score(dict(enumerate([[n] for n in nodes])))},
        },
        'ladders': {
            'merge_rule': 'smallest',
            'merge_floor': len(merge[-1]) if merge else len(truth),
            'split_steps': SPLIT_STEPS,
            'structural_steps': STRUCTURAL_STEPS,
            'split_rules': ['random', 'structural'],
            'noise_levels': list(NOISE_LEVELS),
        },
        'merge': [{'k': len(c), 'Q_ds_ov': score(c)} for c in merge],
        'split': [{'k': len(c), 'Q_ds_ov': score(c)} for c in split],
        'split_structural': [{'k': len(c), 'Q_ds_ov': score(c)} for c in structural],
        'noise': [{'level': level, 'Q_ds_ov': score(c)} for level, c in noise.items()],
    }

    # the merge ladder ends at the one-community cover scored independently above
    # disagreement would mean a broken ladder or a measure that is not a function of its cover
    if merge and len(merge[-1]) == 1:
        floor = record['merge'][-1]['Q_ds_ov']
        if not math.isclose(floor, single, rel_tol=0.0, abs_tol=ORACLE_TOLERANCE):
            msg = f'{stem}: merge floor {floor!r} disagrees with the one-community cover {single!r}'
            raise SystemExit(msg)
    print(f'  {stem:<26} k={record["true_k"]:<4} truth={record["truth"]["Q_ds_ov"]:.4f}', flush=True)
    return record


def main() -> int:
    """Check the oracle, score both planted suites, and write the result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=Path('runs/qds_ladders.json'))
    args = parser.parse_args()

    lfr_index = json.loads((SUITE / 'index.json').read_text())
    sbm_root = SUITE.parent / SBM_DIR
    sbm_index = json.loads((sbm_root / 'sbm_index.json').read_text())
    oracle_graphs = []
    for stem in ('lfr_mu30_on100_om2',):
        benchmark = load_lfr(SUITE / f'{stem}.json.gz')
        oracle_graphs.append((stem, benchmark.graph, benchmark.ground_truth))
    for stem in ('sbm_mu30_on100_om2',):
        benchmark = load_sbm(sbm_root / f'{stem}.json.gz')
        oracle_graphs.append((stem, benchmark.graph, benchmark.ground_truth))
    verdict = oracle(oracle_graphs)
    print(f'oracle: {verdict["checks"]} checks, largest difference {verdict["largest_difference"]:.2e}')

    records = []
    for entry in lfr_index:
        benchmark = load_lfr(SUITE / f'{entry["stem"]}.json.gz')
        records.append(evaluate(entry['stem'], 'lfr', entry, benchmark.graph, benchmark.ground_truth))
    for entry in sbm_index:
        benchmark = load_sbm(sbm_root / f'{entry["stem"]}.json.gz')
        records.append(evaluate(entry['stem'], 'sbm', entry, benchmark.graph, benchmark.ground_truth))

    payload = {'measure': 'Q_ds_ov', 'oracle': verdict, 'records': records}
    args.out.write_text(json.dumps(payload, indent=None, separators=(',', ':')) + '\n')
    print(f'wrote {args.out} ({len(records)} records)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
