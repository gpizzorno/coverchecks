#!/usr/bin/env python3
"""Check LinkRank modularity (Q_lr) against a dense, independent oracle from Kim, Son, and Jeong's published equations.

    python scripts/eval_qlr_oracle.py            # runs/qlr_oracle.json

This script implements LinkRank modularity from the published equations alone--eqs (7)-(9) and (14) of
Kim, Son, and Jeong (2010), dense matrices, block sums over explicit Google matrices, no code shared with
``coverchecks.metrics``--and compares ``linkrank_modularity`` against it under both dangling conventions:

- published (eq 8): a dangling row of the Google matrix is a full teleport, ``1/N``
  (``alpha * a_i + 1 - alpha`` over ``N`` with the walk term zero), so G stays row-stochastic;
- implementation: the dangling row keeps only ``(1 - alpha)/N``—the convention
  deliberately preserved by ``linkrank_modularity`` (see its docstring), under which a
  one-community partition scores ``-alpha * P_dangling`` instead of 0.

In both cases the PageRank vector is the published one (the stationary vector of the published G,
which is also the vector computed by ``networkx.pagerank``), so the two conventions differ only through the
G inside the sum.

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from coverchecks.benchmarks.dblp import load_subsample
from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.benchmarks.ring import ring_of_cliques
from coverchecks.metrics.linkrank_modularity import linkrank_modularity

SUITE = Path('data/lfr-benchmarks')
DBLP = Path('data/dblp-k60x10d')
# the DBLP granularity sweep
GRANULARITY = Path('data/dblp-granularity-x10d')
# the resolution-limit run
RINGS = Path('runs/resolution_limit.json')
ALPHA = 0.85
# the nine partition graphs of the LFR suite (overlap_pct 0.0 in `index.json`)
PARTITION_STEMS = tuple(f'lfr_mu{mu}_on0_om2' for mu in (10, 20, 30, 40, 50, 60, 70, 75, 80))
# inter-ring weights for the §V model-network check, spanning both sides of the w = 1.9 and w = 4.3 transitions
RING_WEIGHTS = (0.5, 1.0, 2.0, 4.0, 8.0)


def weight_matrix(graph: nx.DiGraph) -> tuple[np.ndarray, dict[Any, int]]:
    """Return the dense weight matrix in a fixed node order, and the node -> index map."""
    nodes = sorted(graph.nodes(), key=str)
    index = {node: i for i, node in enumerate(nodes)}
    weights = np.zeros((len(nodes), len(nodes)))
    for u, v, data in graph.edges(data=True):
        weights[index[u], index[v]] += float(data.get('weight', 1.0))
    return weights, index


def google_matrix(weights: np.ndarray, alpha: float, dangling: str) -> np.ndarray:
    """Return eq (8) of Kim et al., dense: `published` keeps the alpha * a_i / N term, `implementation` drops it."""
    n = weights.shape[0]
    out = weights.sum(axis=1)
    walk = np.zeros_like(weights)
    nonzero = out > 0
    walk[nonzero] = weights[nonzero] / out[nonzero, None]
    a = (~nonzero).astype(float)
    if dangling == 'published':
        teleport = (alpha * a + (1.0 - alpha)) / n
    elif dangling == 'implementation':
        teleport = np.full(n, (1.0 - alpha) / n)
    else:  # pragma: no cover - defensive
        msg = f'unknown dangling convention {dangling!r}'
        raise ValueError(msg)
    return alpha * walk + teleport[:, None]


def stationary(google: np.ndarray) -> np.ndarray:
    """Return the PageRank vector of eq (7), solved exactly: (G^T - I) pi = 0 with sum(pi) = 1."""
    n = google.shape[0]
    system = np.vstack([google.T - np.eye(n), np.ones((1, n))])
    rhs = np.zeros(n + 1)
    rhs[-1] = 1.0
    pi, *_ = np.linalg.lstsq(system, rhs, rcond=None)
    return pi


def qlr_dense(weights: np.ndarray, communities: list[list[int]], alpha: float, dangling: str) -> float:
    """Compute eq (14), Q_lr = sum over same-community pairs of (pi_i G_ij - pi_i pi_j), by block sums."""
    google = google_matrix(weights, alpha, dangling)
    pi = stationary(google_matrix(weights, alpha, 'published'))
    q = 0.0
    for members in communities:
        idx = np.asarray(members)
        block = google[np.ix_(idx, idx)]
        q += float(pi[idx] @ block.sum(axis=1)) - float(pi[idx].sum()) ** 2
    return q


def as_index_lists(cover: dict[Any, list[Any]], index: dict[Any, int]) -> list[list[int]]:
    """Map a cover's node lists to dense-matrix indices, dropping nodes absent from the graph."""
    return [[index[node] for node in members if node in index] for members in cover.values()]


def collapsed_form(weights: np.ndarray, communities: list[list[int]], pi: np.ndarray, alpha: float) -> float:
    """Compute `linkrank_modularity`'s collapsed expression, re-derived here with an exact PageRank vector.

    The closed form in `coverchecks.metrics.linkrank_modularity` folds the teleportation terms analytically:
    ``alpha * sum pi_i s_i^in-community + (1 - alpha) |S_c| P_c / n - P_c^2`` per community. This
    re-implementation exists so the algebra can be compared with the dense pair sum at machine
    precision. The comparison against `linkrank_modularity` itself inherits the tolerance of
    `networkx.pagerank`'s power iteration and is necessarily looser.
    """
    n = weights.shape[0]
    out = weights.sum(axis=1)
    q = 0.0
    for members in communities:
        idx = np.asarray(members)
        p_c = float(pi[idx].sum())
        nonzero = idx[out[idx] > 0]
        internal = float((pi[nonzero] * weights[np.ix_(nonzero, idx)].sum(axis=1) / out[nonzero]).sum())
        q += alpha * internal + (1.0 - alpha) * len(idx) * p_c / n - p_c**2
    return q


def dangling_pagerank_mass(weights: np.ndarray, alpha: float) -> float:
    """Return P_dangling, the stationary mass sitting on out-degree-zero nodes, under the published G."""
    pi = stationary(google_matrix(weights, alpha, 'published'))
    return float(pi[weights.sum(axis=1) == 0].sum())


def constructed_checks() -> dict[str, Any]:
    """Check two directed triangles, and a dangling variant that hangs a sink off both of them."""
    plain = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3), (5, 0)])
    dangling = plain.copy()
    dangling.add_edges_from([(1, 6), (4, 6)])  # node 6 has no out-links
    results: dict[str, Any] = {}
    for name, graph, cover in (
        ('no_dangling', plain, {0: [0, 1, 2], 1: [3, 4, 5]}),
        ('dangling', dangling, {0: [0, 1, 2, 6], 1: [3, 4, 5]}),
    ):
        weights, index = weight_matrix(graph)
        communities = as_index_lists(cover, index)
        published = qlr_dense(weights, communities, ALPHA, 'published')
        implementation = qlr_dense(weights, communities, ALPHA, 'implementation')
        closed_form = linkrank_modularity(graph, cover, alpha=ALPHA)
        pi = stationary(google_matrix(weights, ALPHA, 'published'))
        algebra = collapsed_form(weights, communities, pi, ALPHA)
        one_pub = qlr_dense(weights, [list(range(weights.shape[0]))], ALPHA, 'published')
        one_impl = qlr_dense(weights, [list(range(weights.shape[0]))], ALPHA, 'implementation')
        mass = dangling_pagerank_mass(weights, ALPHA)
        results[name] = {
            'published': published,
            'implementation': implementation,
            'closed_form': closed_form,
            'algebra_error': abs(algebra - implementation),
            'one_community_published': one_pub,
            'one_community_implementation': one_impl,
            'dangling_mass': mass,
            'offset_identity_error': abs(one_impl - (-ALPHA * mass)),
        }
    clean = results['no_dangling']
    if abs(clean['published'] - clean['implementation']) > 1e-12:  # noqa: PLR2004
        msg = 'without a dangling node the two conventions must coincide'
        raise AssertionError(msg)
    for name, row in results.items():
        if row['algebra_error'] > 1e-12:  # noqa: PLR2004
            msg = f'{name}: the collapsed form does not equal the dense pair sum at an exact PageRank vector'
            raise AssertionError(msg)
        # 5e-6, not machine precision: `linkrank_modularity` takes pi from networkx's power
        # iteration (tol 1e-6), while the oracle solves the stationary system exactly
        # the algebra check above is the machine-precision comparison
        if abs(row['closed_form'] - row['implementation']) > 5e-6:  # noqa: PLR2004
            msg = f'{name}: linkrank_modularity does not match the dense implementation-convention oracle'
            raise AssertionError(msg)
        if abs(row['one_community_published']) > 1e-10:  # noqa: PLR2004
            msg = f'{name}: a one-community partition must score 0 under the published convention'
            raise AssertionError(msg)
        if row['offset_identity_error'] > 1e-10:  # noqa: PLR2004
            msg = f'{name}: the one-community score must be -alpha * P_dangling under the implementation'
            raise AssertionError(msg)
    return results


def ring_network(m: int, n: int, w: float) -> nx.DiGraph:
    """Build Kim et al.'s §V / Fig. 3 network: n small directed rings of m nodes on a big ring, inter-ring weight w.

    Node (k, i) is position i of ring k. The entrance (k, 0) receives the weight-w link from the
    upstream ring's exit (k - 1, m/2), placed at the opposite side of its ring.
    """
    graph = nx.DiGraph()
    for k in range(n):
        for i in range(m):
            graph.add_edge((k, i), (k, (i + 1) % m), weight=1.0)
        graph.add_edge((k, m // 2), ((k + 1) % n, 0), weight=w)
    return graph


def ring_checks(m: int = 8, n: int = 8) -> dict[str, Any]:
    """Check the oracle's values against the printed analytic curves, eqs (21) and (22), at alpha = 1."""
    rows = []
    matched_offsets = set()
    for w in RING_WEIGHTS:
        graph = ring_network(m, n, w)
        weights, index = weight_matrix(graph)
        embedded = [[index[k, i] for i in range(m)] for k in range(n)]
        eq21 = (m * w + 2 * m) / (m * w + 2 * m + 2 * w) - 1 / n
        eq22 = (m * w + 2 * m - 4) / (m * w + 2 * m + 2 * w) - 1 / n
        q_embedded = qlr_dense(weights, embedded, 1.0, 'published')
        # eq (22)'s assignment (Fig. 5b) located by scanning the rotations of an m-node window
        # along the walk: offset p puts positions p..m-1 of ring k with positions 0..p-1 of ring
        # k + 1 in one community
        shifted = {}
        for p in range(1, m):
            communities = [
                [index[k, i] for i in range(p, m)] + [index[(k + 1) % n, i] for i in range(p)] for k in range(n)
            ]
            shifted[p] = qlr_dense(weights, communities, 1.0, 'published')
        matches = [p for p, q in shifted.items() if abs(q - eq22) < 1e-9]  # noqa: PLR2004
        matched_offsets.update(matches)
        rows.append(
            {
                'w': w,
                'eq21': eq21,
                'oracle_embedded': q_embedded,
                'eq21_error': abs(q_embedded - eq21),
                'eq22': eq22,
                'eq22_max_error': max(abs(q - eq22) for q in shifted.values()),
                'eq22_matching_offsets': matches,
            },
        )
        if abs(q_embedded - eq21) > 1e-9:  # noqa: PLR2004
            msg = f'w={w}: the embedded assignment does not reproduce eq (21)'
            raise AssertionError(msg)
        # at alpha = 1 every rotation of the window reproduces eq (22) exactly: the stationary flow
        # is conserved along each small ring, so each intra-ring cut costs the same wherever the
        # window boundary falls, and the community masses are equal by the big ring's symmetry
        # the identity over the whole family is a stronger anchor than any single rotation, so all m - 1
        # are required
        if len(matches) != m - 1:
            msg = f'w={w}: only rotations {matches} reproduce eq (22). All {m - 1} were measured to'
            raise AssertionError(msg)
    if matched_offsets != set(range(1, m)):
        msg = f'eq (22) should hold for every rotation at every w, found {sorted(matched_offsets)}'
        raise AssertionError(msg)
    return {'m': m, 'n': n, 'alpha': 1.0, 'eq22_rotation_invariant': True, 'weights': rows}


def lfr_checks() -> list[dict[str, Any]]:
    """Score the nine LFR partitions under both conventions, against the closed form and the ordering claim."""
    rows = []
    for stem in PARTITION_STEMS:
        benchmark = load_lfr(SUITE / f'{stem}.json.gz')
        graph, truth = benchmark.graph, benchmark.ground_truth
        weights, index = weight_matrix(graph)
        dangling = int((weights.sum(axis=1) == 0).sum())
        covers = {
            'planted': truth,
            'singletons': {i: [node] for i, node in enumerate(sorted(graph.nodes(), key=str))},
            'one_community': {0: sorted(graph.nodes(), key=str)},
        }
        row: dict[str, Any] = {'stem': stem, 'n_nodes': graph.number_of_nodes(), 'dangling': dangling}
        pi = stationary(google_matrix(weights, ALPHA, 'published'))
        for name, cover in covers.items():
            communities = as_index_lists(cover, index)
            published = qlr_dense(weights, communities, ALPHA, 'published')
            implementation = qlr_dense(weights, communities, ALPHA, 'implementation')
            closed_form = linkrank_modularity(graph, cover, alpha=ALPHA)
            row[name] = {
                'published': published,
                'implementation': implementation,
                'closed_form': closed_form,
                'algebra_error': abs(collapsed_form(weights, communities, pi, ALPHA) - implementation),
                'convention_delta': abs(published - implementation),
                'oracle_delta': abs(closed_form - implementation),
            }
        rows.append(row)
        if dangling:
            msg = f'{stem}: the record below assumes the LFR partitions have no dangling nodes'
            raise AssertionError(msg)
        for name in covers:
            if row[name]['convention_delta'] > 1e-12:  # noqa: PLR2004
                msg = f'{stem} {name}: without dangling nodes the conventions must coincide'
                raise AssertionError(msg)
            if row[name]['algebra_error'] > 1e-10:  # noqa: PLR2004
                msg = f'{stem} {name}: the collapsed form does not equal the dense pair sum'
                raise AssertionError(msg)
            # 2e-4, not machine precision: networkx's power iteration stops at a summed residual
            # below n * 1e-6, which leaves per-node errors near 1e-5 at n = 1,000 and a Q_lr wobble of a few 1e-5
            # the same pi serves every cover scored on a graph, so no within-graph ordering can flip
            # the machine-precision comparison is `algebra_error` above
            if row[name]['oracle_delta'] > 2e-4:  # noqa: PLR2004
                msg = f'{stem} {name}: linkrank_modularity disagrees with the dense oracle'
                raise AssertionError(msg)
        for convention in ('published', 'implementation'):
            floor = max(row['singletons'][convention], row['one_community'][convention])
            if row['planted'][convention] <= floor:
                msg = f'{stem}: the planted cover must outscore both degenerate covers ({convention})'
                raise AssertionError(msg)
    return rows


def _subsample_census(directory: Path, expected: int) -> list[dict[str, Any]]:
    """Count dangling nodes in a directory of DBLP subsamples."""
    rows = []
    for path in sorted(directory.glob('dblp_*seed*.json.gz')):
        sample = load_subsample(path)
        graph = sample.graph
        dangling = sum(1 for node in graph if graph.out_degree(node) == 0)
        rows.append({'stem': path.stem.removesuffix('.json'), 'n_nodes': graph.number_of_nodes(), 'dangling': dangling})
        if dangling:
            msg = f'{path.stem}: DBLP subsamples load reciprocated, so no node should be dangling'
            raise AssertionError(msg)
    if len(rows) != expected:
        msg = f'expected {expected} subsamples in {directory}, found {len(rows)}'
        raise AssertionError(msg)
    return rows


def dblp_census() -> list[dict[str, Any]]:
    """Count dangling nodes in the ten DBLP subsamples."""
    return _subsample_census(DBLP, 10)


def granularity_census() -> list[dict[str, Any]]:
    """Count dangling nodes in the 70 subsamples of the DBLP granularity sweep."""
    return _subsample_census(GRANULARITY, 70)


def ring_census() -> list[dict[str, Any]]:
    """Count dangling nodes in every ring of cliques scored by the resolution-limit run."""
    rows = []
    for record in sorted(json.loads(RINGS.read_text()), key=lambda r: r['n_cliques']):
        graph, _ = ring_of_cliques(record['n_cliques'], record['clique_size'])
        dangling = sum(1 for node in graph if graph.out_degree(node) == 0)
        rows.append(
            {
                'n_cliques': record['n_cliques'],
                'clique_size': record['clique_size'],
                'n_nodes': graph.number_of_nodes(),
                'dangling': dangling,
            },
        )
        if dangling:
            msg = f'ring of {record["n_cliques"]} cliques: its edges are reciprocal, so no node should be dangling'
            raise AssertionError(msg)
    return rows


def main() -> int:
    """Run every check and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=Path('runs/qlr_oracle.json'))
    args = parser.parse_args()

    constructed = constructed_checks()
    print('constructed: closed form agrees. One-community identity holds under both conventions')
    ring = ring_checks()
    print('ring m=n=8: eq (21) reproduced at every w. Eq (22) by every rotation of the window')
    lfr = lfr_checks()
    worst = max(row[name]['oracle_delta'] for row in lfr for name in ('planted', 'singletons', 'one_community'))
    print(f'lfr partitions: 0 dangling nodes. Max |closed form - oracle| = {worst:.2e}')
    dblp = dblp_census()
    print('dblp subsamples: 0 dangling nodes in all 10')
    granularity = granularity_census()
    print('granularity sweep: 0 dangling nodes in all 70')
    rings = ring_census()
    print(f'rings of cliques: 0 dangling nodes in all {len(rings)}')

    payload = {
        'alpha': ALPHA,
        'constructed': constructed,
        'ring': ring,
        'lfr': lfr,
        'dblp': dblp,
        'granularity': granularity,
        'clique_rings': rings,
        'summary': {
            'lfr_dangling_total': sum(row['dangling'] for row in lfr),
            'dblp_dangling_total': sum(row['dangling'] for row in dblp),
            'granularity_dangling_total': sum(row['dangling'] for row in granularity),
            'clique_ring_dangling_total': sum(row['dangling'] for row in rings),
            'max_oracle_delta': worst,
            'max_convention_delta_on_paper_graphs': max(
                row[name]['convention_delta'] for row in lfr for name in ('planted', 'singletons', 'one_community')
            ),
        },
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
