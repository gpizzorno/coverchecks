"""Planted overlapping benchmark from a degree-corrected block model."""

from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path

import networkx as nx

from coverchecks.benchmarks.lfr import LFRBenchmark

# location to write a generated suite
SBM_DIR = 'sbm-benchmarks'

# spread of the log-normal
# used to draw out- and in-propensities
DEFAULT_SIGMA = 0.7


def _sizes(n_nodes: int, min_community: int, max_community: int, rng: random.Random) -> list[int]:
    """Draw community sizes uniformly until they cover the node set.

    Arguments:
        n_nodes: Nodes to be covered by the communities between them.
        min_community: Smallest permitted community.
        max_community: Largest permitted community.
        rng: Seeded generator.

    Returns:
        Community sizes, summing to at least `n_nodes`.

    """
    sizes: list[int] = []
    while sum(sizes) < n_nodes:
        sizes.append(rng.randint(min_community, max_community))
    return sizes


def _assign(  # noqa: PLR0913
    n_nodes: int,
    sizes: list[int],
    on: int,
    om: int,
    min_community: int,
    rng: random.Random,
) -> dict[int, list[int]]:
    """Place every node in one community and `on` of them in `om`.

    Arguments:
        n_nodes: Number of nodes.
        sizes: Target community sizes.
        on: Number of nodes getting more than one membership.
        om: Memberships for those nodes.
        min_community: Smallest size the last community may have without being merged into the one before.
        rng: Seeded generator.

    Returns:
        Community id -> members.

    """
    nodes = list(range(n_nodes))
    rng.shuffle(nodes)
    # fill each community to its drawn size
    cover: dict[int, list[int]] = {}
    cursor = 0
    for community, size in enumerate(sizes):
        if cursor >= n_nodes:
            break
        cover[community] = nodes[cursor : cursor + size]
        cursor += size
    if cursor < n_nodes:
        cover[len(cover) - 1].extend(nodes[cursor:])
    # the last community holds the remainder
    # so merge it if it falls below `min_community`
    last = len(cover) - 1
    if len(cover) > 1 and len(cover[last]) < min_community:
        cover[last - 1].extend(cover.pop(last))

    overlapping = set(rng.sample(nodes, min(on, n_nodes)))
    home = {node: c for c, members in cover.items() for node in members}
    for node in overlapping:
        others = [c for c in cover if c != home[node]]
        for extra in rng.sample(others, min(om - 1, len(others))):
            cover[extra].append(node)
    return {c: sorted(m) for c, m in cover.items() if m}


def _rates(
    out: list[float],
    inn: list[float],
    memberships: list[set[int]],
    mu: float,
    target_edges: float,
) -> tuple[float, float]:
    """Solve the within- and between-community rates that hit both the degree and the mixing.

    The rates are solved in closed form, so that the expected edge count is `target_edges` and its
    expected external share is `mu` on every graph.

    Arguments:
        out: Per-node out-propensity.
        inn: Per-node in-propensity.
        memberships: Per-node community set.
        mu: Requested external edge fraction.
        target_edges: Expected number of edges wanted.

    Returns:
        `(omega_in, omega_out)`, the within- and between-community rates.

    """
    n_nodes = len(out)
    shared_mass = total_mass = 0.0
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            mass = out[i] * inn[j]
            total_mass += mass
            if memberships[i] & memberships[j]:
                shared_mass += mass
    external_mass = total_mass - shared_mass
    return (
        (1.0 - mu) * target_edges / shared_mass if shared_mass else 0.0,
        mu * target_edges / external_mass if external_mass else 0.0,
    )


def generate_sbm(  # noqa: PLR0913
    n_nodes: int = 1000,
    mu: float = 0.3,
    average_degree: float = 15.0,
    min_community: int = 30,
    max_community: int = 100,
    on: int = 0,
    om: int = 2,
    sigma: float = DEFAULT_SIGMA,
    seed: int = 42,
) -> LFRBenchmark:
    """Generate one directed graph with a planted overlapping cover.

    The degree-corrected block model of Karrer and Newman (2011), in the overlapping form of
    Ball et al. (2011). Both are undirected, and the directed form here is this package's. Each
    node has an out- and an in-propensity drawn from a log-normal, and the ordered pair `(i, j)` is
    joined with probability `1 - exp(-out_i in_j omega)`, where `omega` is the within- or
    between-community rate.

    Arguments:
        n_nodes: Number of vertices.
        mu: Requested fraction of edges running between nodes sharing no community. The
            realized value can differ, so it is measured by `describe()['realised_mu']`.
        average_degree: Target mean out-degree.
        min_community: Smallest planted community.
        max_community: Largest planted community.
        on: Nodes given more than one membership.
        om: Memberships each of those nodes receives.
        sigma: Spread of the log-normal propensity distribution.
        seed: Seeds the community sizes, the assignment, the propensities, and the edge draw.

    Returns:
        The graph and its planted cover, in the same container as the LFR suite.

    Raises:
        ValueError: if `mu` is outside [0, 1) or `om` exceeds the number of communities.

    """
    if not 0.0 <= mu < 1.0:
        msg = f'mu must be in [0, 1), got {mu}'
        raise ValueError(msg)
    rng = random.Random(seed)

    sizes = _sizes(n_nodes, min_community, max_community, rng)
    cover = _assign(n_nodes, sizes, on, om, min_community, rng)
    if om > len(cover):
        msg = f'om={om} exceeds the {len(cover)} communities planted'
        raise ValueError(msg)

    memberships = [set() for _ in range(n_nodes)]
    for community, members in cover.items():
        for node in members:
            memberships[node].add(community)

    out = [math.exp(rng.gauss(0.0, sigma)) for _ in range(n_nodes)]
    inn = [math.exp(rng.gauss(0.0, sigma)) for _ in range(n_nodes)]

    omega_in, omega_out = _rates(out, inn, memberships, mu, average_degree * n_nodes)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_nodes))
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            rate = out[i] * inn[j] * (omega_in if memberships[i] & memberships[j] else omega_out)
            # one Bernoulli draw per ordered pair
            # the Poisson model's P(at least one edge)
            if rng.random() < 1.0 - math.exp(-rate):
                graph.add_edge(i, j)

    return LFRBenchmark(
        graph=graph,
        ground_truth=cover,
        params={
            'model': 'directed degree-corrected block model, overlapping',
            'n_nodes': n_nodes,
            'mu': mu,
            'average_degree': average_degree,
            'min_community': min_community,
            'max_community': max_community,
            'on': on,
            'om': om,
            'sigma': sigma,
            'seed': seed,
            'weighted': False,
        },
    )


def load_sbm(path: str | Path) -> LFRBenchmark:
    """Read a suite member written by :meth:`LFRBenchmark.save`.

    Arguments:
        path: The gzipped JSON file.

    Returns:
        The benchmark, with isolated nodes restored from the planted cover.

    """
    with gzip.open(Path(path), 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    graph = nx.DiGraph()
    graph.add_edges_from((u, v) for u, v in payload['edges'])
    for members in payload['ground_truth'].values():
        graph.add_nodes_from(members)
    return LFRBenchmark(
        graph=graph,
        ground_truth={int(k): v for k, v in payload['ground_truth'].items()},
        params=payload.get('params', {}),
    )
