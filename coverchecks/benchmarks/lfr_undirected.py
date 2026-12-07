"""Undirected, non-overlapping LFR benchmark (Lancichinetti, Fortunato, and Radicchi, 2008)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable

import networkx as nx

from coverchecks.benchmarks.lfr import LFRBenchmark, _community_sizes

# rematching passes for stubs with a pairing that was a self-loop,
# a duplicate, or (external) internal
_REMATCH_PASSES = 50


def _mean_power_law(exponent: float, low: float, high: float) -> float:
    """Return the mean of the continuous power law `k^-exponent` on `[low, high]`."""

    def integral(power: float) -> float:
        if abs(power + 1.0) < 1e-12:  # noqa: PLR2004
            return math.log(high / low)
        return (high ** (power + 1.0) - low ** (power + 1.0)) / (power + 1.0)

    return integral(1.0 - exponent) / integral(-exponent)


def solve_min_degree(exponent: float, average_degree: float, max_degree: int) -> float:
    """Return the `k_min` at which the power law on `[k_min, max_degree]` has mean `average_degree`.

    Raises:
        ValueError: if no `k_min` in `[1, max_degree]` reaches the mean.

    """
    low, high = 1.0, float(max_degree)
    if not _mean_power_law(exponent, low, max_degree) <= average_degree < max_degree:
        msg = f'no minimum degree gives mean {average_degree} with exponent {exponent} and maximum {max_degree}'
        raise ValueError(msg)
    for _ in range(200):
        middle = (low + high) / 2
        if _mean_power_law(exponent, middle, max_degree) < average_degree:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _degree_sequence(count: int, exponent: float, low: float, high: int, rng: random.Random) -> list[int]:
    """Draw degrees by inverse transform on the continuous power law `[low, high]`, then round.

    `low` stays continuous, unlike in the shared integer sampler, which rounds it before drawing.
    """
    degrees = []
    for _ in range(count):
        u = rng.random()
        if abs(exponent - 1.0) < 1e-12:  # noqa: PLR2004
            value = low * (high / low) ** u
        else:
            power = 1.0 - exponent
            value = (low**power + u * (high**power - low**power)) ** (1.0 / power)
        degrees.append(min(high, max(1, round(value))))
    return degrees


def _match(stubs: list[int], rng: random.Random, allowed: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """Pair stubs at random into edges accepted by `allowed(u, v)`, and drop the rest."""
    edges: set[tuple[int, int]] = set()
    pending = list(stubs)
    for _ in range(_REMATCH_PASSES):
        rng.shuffle(pending)
        left = []
        for index in range(0, len(pending) - 1, 2):
            u, v = pending[index], pending[index + 1]
            key = (min(u, v), max(u, v))
            if u != v and key not in edges and allowed(u, v):
                edges.add(key)
            else:
                left += [u, v]
        if len(pending) % 2:
            left.append(pending[-1])
        if len(left) == len(pending) or len(left) < 2:  # noqa: PLR2004
            break
        pending = left
    return sorted(edges)


def generate_lfr_undirected(  # noqa: PLR0913
    n_nodes: int = 1000,
    tau1: float = 2.0,
    tau2: float = 1.0,
    mu: float = 0.1,
    average_degree: float = 20.0,
    max_degree: int = 50,
    min_community: int = 10,
    max_community: int = 50,
    seed: int = 42,
) -> LFRBenchmark:
    """Generate an undirected LFR graph with a planted partition.

    The construction of Lancichinetti, Fortunato, and Radicchi (2008), with the minimum degree solved
    so that the expected mean is `average_degree`. Nodes are placed, highest internal degree first, in
    a community larger than their internal degree, or else in the largest one with room, their
    internal degree capped to fit. A stub that cannot be matched without a self-loop, a duplicate
    edge, or (for an external stub) an internal edge is dropped. The defaults of `max_degree`,
    `min_community`, and `max_community` are values given for this benchmark by Lancichinetti and Fortunato's
    comparative analysis (2009:6, Physical Review E 80, 056117).

    Arguments:
        n_nodes: number of nodes.
        tau1: degree exponent (LFR's gamma).
        tau2: community-size exponent (LFR's beta), which may be 1.
        mu: mixing parameter, with its realized value in `describe()['realised_mu']`.
        average_degree: target mean degree.
        max_degree: largest degree.
        min_community: smallest community size.
        max_community: largest community size.
        seed: seed for a local RNG.

    Returns:
        The graph as a reciprocated `DiGraph`, its planted partition, and its parameters.

    Raises:
        ValueError: if `mu` is outside [0, 1] or the degree bounds cannot give the mean.

    """
    if not 0.0 <= mu <= 1.0:
        msg = f'mu must be in [0, 1], got {mu}'
        raise ValueError(msg)
    rng = random.Random(seed)
    min_degree = solve_min_degree(tau1, average_degree, max_degree)
    degrees = _degree_sequence(n_nodes, tau1, min_degree, max_degree, rng)
    internal = [round((1.0 - mu) * k) for k in degrees]

    sizes = _community_sizes(n_nodes, tau2, min_community, max_community, rng)
    capacity = dict(enumerate(sizes))
    community: dict[int, int] = {}
    for node in sorted(range(n_nodes), key=lambda v: (-internal[v], v)):
        roomy = [c for c, free in capacity.items() if free > 0 and sizes[c] > internal[node]]
        if roomy:
            chosen = rng.choice(roomy)
        else:
            chosen = max((c for c, free in capacity.items() if free > 0), key=lambda c: sizes[c])
            internal[node] = sizes[chosen] - 1
        community[node] = chosen
        capacity[chosen] -= 1

    members: dict[int, list[int]] = defaultdict(list)
    for node in range(n_nodes):
        members[community[node]].append(node)

    graph = nx.Graph()
    graph.add_nodes_from(range(n_nodes))
    for nodes in members.values():
        stubs = [node for node in nodes for _ in range(internal[node])]
        graph.add_edges_from(_match(stubs, rng, lambda _u, _v: True))
    external = [node for node in range(n_nodes) for _ in range(degrees[node] - internal[node])]
    graph.add_edges_from(_match(external, rng, lambda u, v: community[u] != community[v]))

    directed = nx.DiGraph()
    directed.add_nodes_from(range(n_nodes))
    directed.add_edges_from((u, v) for a, b in graph.edges() for u, v in ((a, b), (b, a)))
    params = {
        'n_nodes': n_nodes,
        'tau1': tau1,
        'tau2': tau2,
        'mu': mu,
        'average_degree': average_degree,
        'max_degree': max_degree,
        'min_community': min_community,
        'max_community': max_community,
        'min_degree_solved': round(min_degree, 6),
        'undirected': True,
        'weighted': False,
        'seed': seed,
        'generator': 'coverchecks.benchmarks.lfr_undirected',
    }
    return LFRBenchmark(graph=directed, ground_truth={c: sorted(m) for c, m in members.items()}, params=params)
