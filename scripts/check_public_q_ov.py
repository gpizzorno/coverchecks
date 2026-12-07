#!/usr/bin/env python3
"""Check a public implementation of Nicosia et al.'s overlapping modularity against its definition.

python scripts/check_public_q_ov.py                     # runs/public_q_ov.json, at the pinned versions
sh scripts/make_latest_env.sh                           # once: .venv-latest, the latest releases + graph-tool
.venv-latest/bin/python scripts/check_public_q_ov.py --out runs/public_q_ov_latest.json

"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import inspect
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from typing import Any

import igraph
import networkx as nx
from cdlib import NodeClustering, evaluation

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.metrics.overlapping_modularity import modularity_ov

SIZES = (200, 1000)
DENSITIES = (0.01, 0.05)
SEEDS = (1, 2, 3, 4, 5)
LOUVAIN_SEED = 1


def cdlib_q_ov(graph: nx.Graph | nx.DiGraph, communities: list[list[Any]]) -> float:
    """Score a cover, given as a list of communities, with cdlib's `link_modularity`."""
    return evaluation.link_modularity(graph, NodeClustering(communities, graph, 'cover')).score  # ty: ignore[missing-attribute]


def coverchecks_q_ov(graph: nx.Graph | nx.DiGraph, communities: list[list[Any]]) -> float:
    """Score the same cover with this project's `modularity_ov`."""
    return modularity_ov(graph, dict(enumerate(communities)))


def both(graph: nx.Graph | nx.DiGraph, communities: list[list[Any]]) -> dict[str, float]:
    """Score one cover with both implementations."""
    return {'cdlib': cdlib_q_ov(graph, communities), 'mltc': coverchecks_q_ov(graph, communities)}


def structureless() -> list[dict[str, Any]]:
    """Score the single-community cover of G(n, p), required by Nicosia's condition (i) to score zero."""
    rows = []
    for n in SIZES:
        for p in DENSITIES:
            for seed in SEEDS:
                graph = nx.gnp_random_graph(n, p, seed=seed)
                rows.append(
                    {
                        'n': n,
                        'p': p,
                        'seed': seed,
                        'edges': graph.number_of_edges(),
                        'single': both(graph, [list(graph.nodes())]),
                    },
                )
    return rows


def karate() -> dict[str, Any]:
    """Karate's single community against its Louvain partition (a seeded run of networkx's Louvain)."""
    graph = nx.karate_club_graph()
    partition = [sorted(c) for c in nx.community.louvain_communities(graph, seed=LOUVAIN_SEED)]
    return {
        'louvain_seed': LOUVAIN_SEED,
        'louvain_k': len(partition),
        'single': both(graph, [list(graph.nodes())]),
        'louvain': both(graph, partition),
        'newman_louvain': nx.community.modularity(graph, partition),
    }


def lfr_partitions(suite: Path) -> list[dict[str, Any]]:
    """Score the planted partition and the single community on each zero-overlap graph of the suite."""
    rows: list[dict[str, Any]] = []
    for entry in json.loads((suite / 'index.json').read_text()):
        if entry['overlap_pct'] != 0:
            continue
        benchmark = load_lfr(suite / f'{entry["stem"]}.json.gz')
        graph = benchmark.graph
        planted = [list(members) for members in benchmark.ground_truth.values()]
        rows.append(
            {
                'stem': entry['stem'],
                'requested_mu': entry['requested_mu'],
                'n_nodes': graph.number_of_nodes(),
                'true_k': len(planted),
                'planted': both(graph, planted),
                'single': both(graph, [list(graph.nodes())]),
            },
        )
        print(
            f'  {entry["stem"]:<22} cdlib planted {rows[-1]["planted"]["cdlib"]:+.4f} '
            f'single {rows[-1]["single"]["cdlib"]:+.4f}',
        )
    return rows


def lazar(graph: nx.Graph, communities: list[list[Any]]) -> float:
    """Lázár et al.'s overlapping modularity, Eq. 5, written from the paper for a simple undirected graph.

    Each community scores the mean over its nodes of (edges inside, less edges out) over (degree times the node's
    number of communities), times its edge density. A community of one node scores zero. The measure is the mean
    over communities.
    """
    memberships: dict[Any, int] = {}
    for members in communities:
        for node in set(members):
            memberships[node] = memberships.get(node, 0) + 1
    total = 0.0
    for members in communities:
        inside = set(members)
        if len(inside) < 2:  # noqa: PLR2004
            continue
        strength = sum(
            (sum(1 for j in graph[i] if j in inside and j != i) - sum(1 for j in graph[i] if j not in inside))
            / (graph.degree(i) * memberships[i])
            for i in inside
            if graph.degree(i) > 0
        )
        edges = graph.subgraph(inside).number_of_edges()
        total += strength / len(inside) * edges / (len(inside) * (len(inside) - 1) / 2)
    return total / len(communities)


def _random_cover(graph: nx.Graph, rng: random.Random, k: int) -> list[list[Any]]:
    """Return a random cover, each node in one to three of `k` communities."""
    communities: list[list[Any]] = [[] for _ in range(k)]
    for node in graph:
        for c in rng.sample(range(k), rng.randint(1, 3)):
            communities[c].append(node)
    return [c for c in communities if c]


def graph_tool_check(cases: list[tuple[str, nx.Graph, list[list[Any]]]]) -> dict[str, Any]:
    """Score each cover with graph-tool's `modularity`, against Newman's of the partition by shared memberships.

    The weights carried by karate in networkx are left out on both sides (`weight=None`): graph-tool is given none.
    """
    import graph_tool.all as gt  # noqa: PLC0415

    rows: list[dict[str, Any]] = []
    for name, graph, cover in cases:
        nodes = list(graph)
        index = {node: i for i, node in enumerate(nodes)}
        g = gt.Graph(directed=False)
        g.add_vertex(len(nodes))
        g.add_edge_list([(index[u], index[v]) for u, v in graph.edges()])
        labels = g.new_vp('vector<int>')
        for c, members in enumerate(cover):
            for node in set(members):
                labels[index[node]].append(c)
        shared: dict[tuple[int, ...], list[Any]] = {}
        for node in nodes:
            shared.setdefault(tuple(labels[index[node]]), []).append(node)
        rows.append(
            {
                'case': name,
                'overlapping': any(len(labels[v]) > 1 for v in g.vertices()),
                'graph_tool': gt.modularity(g, labels),
                'newman_shared_memberships': nx.community.modularity(graph, list(shared.values()), weight=None),
            },
        )
    return {
        'modularity_signature': str(inspect.signature(gt.modularity)),
        'covers': rows,
        'largest_difference': max(abs(r['graph_tool'] - r['newman_shared_memberships']) for r in rows),
    }


def other_implementations(suite: Path) -> dict[str, Any]:
    """Check cdlib's Lázár measure against its definition, and whether networkx, igraph, and graph-tool score covers."""
    rng = random.Random(7)
    cases = []
    karate = nx.karate_club_graph()
    cases.append(('karate, Louvain', karate, [sorted(c) for c in nx.community.louvain_communities(karate, seed=1)]))
    for seed in SEEDS:
        graph = nx.gnp_random_graph(200, 0.05, seed=seed)
        cases.append((f'G(200, 0.05) seed {seed}, random cover', graph, _random_cover(graph, rng, 8)))
    for entry in json.loads((suite / 'index.json').read_text()):
        if entry['overlap_pct'] == 0:
            continue
        benchmark = load_lfr(suite / f'{entry["stem"]}.json.gz')
        graph = nx.Graph(benchmark.graph.to_undirected())  # the measure is defined on undirected graphs
        cases.append((f'{entry["stem"]}, planted cover', graph, [list(m) for m in benchmark.ground_truth.values()]))
    rows: list[dict[str, Any]] = []
    for name, graph, cover in cases:
        library = evaluation.modularity_overlap(graph, NodeClustering(cover, graph, 'cover')).score
        rows.append({'case': name, 'cdlib': library, 'definition': lazar(graph, cover)})
    try:
        nx.community.modularity(karate, [[0, 1, 2], [2, 3, 4], list(range(4, 34))])
        networkx_refuses = None
    except nx.NetworkXError as error:
        networkx_refuses = type(error).__name__
    return {
        'lazar': rows,
        'lazar_largest_difference': max(abs(r['cdlib'] - r['definition']) for r in rows),
        'networkx_refuses_a_cover': networkx_refuses,
        'igraph_modularity_signature': str(inspect.signature(igraph.Graph.modularity)),
        'graph_tool': graph_tool_check(cases) if importlib.util.find_spec('graph_tool') else None,
    }


def _graph_tool_version() -> str:
    """Return graph-tool's version from the module: the conda-forge build has no pip metadata to read it from."""
    import graph_tool  # noqa: PLC0415

    return graph_tool.__version__.split()[0]


def main() -> int:
    """Score every case and write the result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--suite', type=Path, default=Path('data/lfr-benchmarks'))
    parser.add_argument('--out', type=Path, default=Path('runs/public_q_ov.json'))
    args = parser.parse_args()
    payload = {
        'checked': datetime.datetime.now(datetime.UTC).date().isoformat(),
        'versions': {
            'python': platform.python_version(),
            'cdlib': version('cdlib'),
            'networkx': version('networkx'),
            'igraph': version('igraph'),
            **({'graph-tool': _graph_tool_version()} if importlib.util.find_spec('graph_tool') else {}),
        },
        'implementation': 'cdlib.evaluation.link_modularity',
        'structureless': structureless(),
        'karate': karate(),
        'lfr_partitions': lfr_partitions(args.suite),
        'other_implementations': other_implementations(args.suite),
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
