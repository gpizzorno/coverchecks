"""Community Detection in Directed And Weighted Networks--CD-DAWN--Kumar et al. 2025."""

from __future__ import annotations

import random
from typing import Any, cast

import networkx as nx

# Kumar et al.'s recommended thresholds
DEFAULT_RHO = 0.30
DEFAULT_THETA = 0.40


class _Weights:
    """Cached arc weights, strengths, and neighbour sets of a directed graph, self-loops left out."""

    def __init__(self, graph: nx.DiGraph, weight: str | None) -> None:
        self.graph = graph
        self.weight = weight
        self.out: dict[Any, dict[Any, float]] = {}
        self.inn: dict[Any, dict[Any, float]] = {}
        for node in graph:
            self.out[node] = {}
            self.inn[node] = {}
        for source, target, data in graph.edges(data=True):
            if source == target:
                continue
            w = float(data.get(weight, 1.0)) if weight is not None else 1.0
            self.out[source][target] = self.out[source].get(target, 0.0) + w
            self.inn[target][source] = self.inn[target].get(source, 0.0) + w

        self.s_out = {n: sum(d.values()) for n, d in self.out.items()}
        self.s_in = {n: sum(d.values()) for n, d in self.inn.items()}
        self.strength = {n: self.s_out[n] + self.s_in[n] for n in graph}
        self.neighbours = {n: set(self.out[n]) | set(self.inn[n]) for n in graph}

    def w(self, source: Any, target: Any) -> float:
        """Return the weight of source -> target, zero when the arc is absent."""
        return self.out[source].get(target, 0.0)

    def second_neighbourhood(self, node: Any) -> set[Any]:
        """Return N^2_u, the neighbours of `node` and their neighbours, without `node` itself."""
        out = set(self.neighbours[node])
        for neighbour in self.neighbours[node]:
            out |= self.neighbours[neighbour]
        out.discard(node)
        return out


def directed_weighted_centrality(
    graph: nx.DiGraph,
    weight: str | None = None,
) -> dict[Any, float]:
    """Return the directed, weighted centrality of Eq. 1, a node's strength plus the arc weight amongst its neighbours.

    The sum over neighbour pairs is read as over unordered pairs, so each arc amongst the neighbours counts once.
    """
    cache = _Weights(graph, weight)
    centrality: dict[Any, float] = {}
    for node in graph:
        nbrs = cache.neighbours[node]
        internal = 0.0
        for w_node in nbrs:
            for x_node in cache.out[w_node]:
                if x_node in nbrs and x_node != w_node:
                    internal += cache.out[w_node][x_node]
        centrality[node] = cache.strength[node] + internal
    return centrality


def _rho(cache: _Weights, source: Any, target: Any) -> float:
    """Return rho of Eq. 4, the asymmetric half of directed node proximity.

    The first term is the share of `source`'s out-strength that reaches `target` directly or through their shared
    intermediaries, and the second the share of those intermediaries' out-strength that reaches `target`. A term
    with a zero denominator is itself zero.
    """
    shared = set(cache.out[source]) & set(cache.inn[target])

    out_strength = cache.s_out[source]
    first = 0.0
    if out_strength:
        first = (sum(cache.w(source, k) for k in shared) + cache.w(source, target)) / out_strength

    denominator = sum(cache.s_out[k] for k in shared)
    second = (sum(cache.w(k, target) for k in shared) / denominator) if denominator else 0.0

    return 0.5 * (first + second)


def directed_node_proximity(
    graph: nx.DiGraph,
    source: Any,
    target: Any,
    weight: str | None = None,
) -> float:
    """Return the directed node proximity of Eq. 5, ``max(rho(u, v), rho(v, u))``, building a cache per call."""
    cache = _Weights(graph, weight)
    return max(_rho(cache, source, target), _rho(cache, target, source))


def _overlap(cache: _Weights, first: set[Any], second: set[Any]) -> float:
    """Return the overlap of Eq. 6, the edge weight between two communities over the smaller of their strengths."""
    strength_first = sum(cache.strength[n] for n in first)
    strength_second = sum(cache.strength[n] for n in second)
    smaller = min(strength_first, strength_second)
    if not smaller:
        return 0.0

    inner, outer = (first, second) if len(first) <= len(second) else (second, first)
    total = 0.0
    for node in inner:
        for other, w in cache.out[node].items():
            if other in outer:
                total += w
        for other, w in cache.inn[node].items():
            if other in outer:
                total += w
    return total / smaller


def _merge_communities(
    cache: _Weights,
    communities: dict[int, set[Any]],
    theta: float,
    rng: random.Random,
) -> dict[int, set[Any]]:
    """Merge communities by Algorithm 2 (MERGE-COMS), in the form run by the authors' binary.

    Two rules follow the binary, not the pseudocode. A candidate is any community no smaller than `C` that holds an
    out-neighbour of a member of `C`, where the paper asks for a shared node. A community below the mean size merges
    into its arg-max overlaps whatever `theta`, and one at or above the mean uses `theta` alone. The mean size is
    computed once, before any merging, with integer division.
    """
    if not communities:
        return communities

    mean_size = sum(len(c) for c in communities.values()) // len(communities)

    members: dict[Any, set[int]] = {}
    for label, community in communities.items():
        for node in community:
            members.setdefault(node, set()).add(label)

    labels = list(communities)
    while labels:
        label = labels.pop(rng.randrange(len(labels)))
        community = communities.get(label)
        if not community:
            continue

        candidates = _merge_candidates(cache, communities, members, community, label)
        targets = _merge_targets(cache, communities, community, candidates, theta, mean_size)

        if not targets:
            continue
        for target in targets:
            for node in community:
                communities[target].add(node)
                members[node].discard(label)
                members[node].add(target)
        del communities[label]
    return communities


def _merge_candidates(
    cache: _Weights,
    communities: dict[int, set[Any]],
    members: dict[Any, set[int]],
    community: set[Any],
    label: int,
) -> set[int]:
    """Return the communities reachable by an out-edge from `community` and no smaller than it."""
    candidates: set[int] = set()
    for node in community:
        for neighbour in cache.out[node]:
            if neighbour in community:
                continue
            for other in members.get(neighbour, ()):
                if other != label and other in communities and len(communities[other]) >= len(community):
                    candidates.add(other)
    return candidates


def _merge_targets(  # noqa: PLR0913
    cache: _Weights,
    communities: dict[int, set[Any]],
    community: set[Any],
    candidates: set[int],
    theta: float,
    mean_size: int,
) -> set[int]:
    """Return the merge targets of `community` amongst the candidates.

    Below the mean size these are the candidates of greatest positive overlap,
    and at or above it those with an overlap reaching `theta`.
    """
    if len(community) >= mean_size:
        return {c for c in candidates if _overlap(cache, community, communities[c]) >= theta}

    best = 0.0
    targets: set[int] = set()
    for other in candidates:
        value = _overlap(cache, community, communities[other])
        if value > best:
            best, targets = value, {other}
        elif value == best and targets:
            targets.add(other)
    return targets


def _expansion_set(
    cache: _Weights,
    node: Any,
    rho0: float,
) -> tuple[dict[Any, float], set[Any]]:
    """Return a seed's proximities and expansion set (Algorithm 1, line 5).

    The set holds every second-neighbourhood node above `rho0` and every one at the maximum, reading "or
    rho_dnp(u, v) is maximum" literally, so it is empty only when the seed has no second neighbourhood.
    """
    proximities = {
        other: max(_rho(cache, node, other), _rho(cache, other, node)) for other in cache.second_neighbourhood(node)
    }
    if not proximities:
        return proximities, set()
    strongest = max(proximities.values())
    expansion = {o for o, value in proximities.items() if value > rho0 or value >= strongest}
    return proximities, expansion


def _sort_key(node: Any) -> tuple[int, Any]:
    """Return a sort key that orders numeric node IDs by value, before any other ID by `repr`.

    Ties on centrality thus go to the smallest node ID, as in the binary.
    """
    if isinstance(node, int | float):
        return (0, node)
    return (1, repr(node))


def _group_by_membership(membership: dict[Any, set[int]]) -> dict[int, set[Any]]:
    """Group the nodes that share a membership label into one community per label (Algorithm 1, lines 18-20)."""
    communities: dict[int, set[Any]] = {}
    for node, labels in membership.items():
        for label in labels:
            communities.setdefault(label, set()).add(node)
    return communities


def cd_dawn(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    rho0: float = DEFAULT_RHO,
    theta0: float = DEFAULT_THETA,
    weight: str | None = None,
    min_community_size: int = 1,
    seed: int = 42,
) -> dict[int, list[Any]]:
    """Detect overlapping communities in a directed, weighted network (Kumar et al. 2025, Algorithm 1).

    Arguments:
        graph: NetworkX graph. An undirected one is read as both arcs of every edge.
        rho0: Directed node proximity threshold for admitting a node to a seed's community, in [0, 1].
        theta0: Overlap threshold for merging two communities, non-negative.
        weight: Edge attribute to read as weight, or None to treat the graph as unweighted.
        min_community_size: Drop communities below this. It is not in the paper, and 1 keeps the paper's output.
        seed: Seed for the RNG used by Algorithm 2 to draw labels, the method's only randomness.

    Returns:
        Community ID -> list of node IDs, nodes free to appear in several.

    """
    if not 0.0 <= rho0 <= 1.0:
        msg = f'rho0 must be in [0, 1], got {rho0}'
        raise ValueError(msg)
    if theta0 < 0.0:
        msg = f'theta0 must be non-negative, got {theta0}'
        raise ValueError(msg)

    directed = cast('nx.DiGraph', graph.to_directed() if not graph.is_directed() else graph)
    cache = _Weights(directed, weight)
    rng = random.Random(seed)

    centrality = directed_weighted_centrality(directed, weight)
    unassigned = set(directed.nodes())
    membership: dict[Any, set[int]] = {node: set() for node in directed}
    next_label = 0

    # seeds in descending centrality, fixed up front, ties broken by node ID
    order = sorted(directed.nodes(), key=lambda n: (-centrality[n], _sort_key(n)))

    for node in order:
        if node not in unassigned:
            continue

        proximities, expansion = _expansion_set(cache, node, rho0)

        inherited: set[int] = set()
        for other in expansion:
            inherited |= membership[other]
            # the whole expansion set leaves the seed pool, assigned or not
            # as in the paper's Fig. 3 and the binary
            unassigned.discard(other)
        if not inherited:
            inherited = {next_label}
            next_label += 1
        membership[node] |= inherited
        unassigned.discard(node)

        for other in expansion:
            if not membership[other] and proximities[other] > rho0:
                membership[other] |= inherited

    communities = _group_by_membership(membership)
    communities = _merge_communities(cache, communities, theta0, rng)

    return {
        index: sorted(members, key=repr)
        for index, members in enumerate(communities.values())
        if len(members) >= min_community_size
    }
