"""Directed LFR-style benchmark graphs with planted overlapping communities."""

from __future__ import annotations

import gzip
import json
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

# passes of stub re-matching
# each retries only the stubs the previous one could not place
_WIRE_ROUNDS = 6

# tolerance for treating the power-law exponent as exactly 1
_EXPONENT_ONE_TOLERANCE = 1e-9

# minimum number of memberships for a node to be considered overlapping
_MIN_OVERLAPPING_MEMBERSHIPS = 2

# default weight mixing, a constant rather than `mu`
# so that a sweep varies the topology alone
_DEFAULT_WEIGHT_MU = 0.3

# above this value, the weight signal inverts
_WEIGHT_MU_SIGNAL_LIMIT = 0.5


@dataclass
class LFRBenchmark:
    """A directed benchmark graph with its planted overlapping cover."""

    graph: nx.DiGraph
    ground_truth: dict[int, list[int]]
    params: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        """Write the benchmark to a gzipped JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        weighted = bool(self.params.get('weighted'))
        edges = (
            [[int(u), int(v), float(d.get('weight', 1.0))] for u, v, d in self.graph.edges(data=True)]
            if weighted
            else [[int(u), int(v)] for u, v in self.graph.edges()]
        )
        payload = {
            'edges': edges,
            'weighted': weighted,
            'ground_truth': {str(k): [int(n) for n in v] for k, v in self.ground_truth.items()},
            'params': self.params,
            'stats': self.describe(),
        }
        with gzip.open(path, 'wt', encoding='utf-8') as handle:
            json.dump(payload, handle)
        return path

    def describe(self) -> dict[str, Any]:
        """Return the realized properties of the graph and its planted cover."""
        memberships: dict[int, int] = defaultdict(int)
        for members in self.ground_truth.values():
            for node in members:
                memberships[node] += 1

        n_nodes = self.graph.number_of_nodes()
        n_edges = self.graph.number_of_edges()
        sizes = [len(m) for m in self.ground_truth.values()]
        labelled = len(memberships)
        overlapping = sum(1 for count in memberships.values() if count > 1)

        internal = 0
        node_comms = {node: set() for node in self.graph}
        for comm, members in self.ground_truth.items():
            for node in members:
                node_comms[node].add(comm)
        for source, target in self.graph.edges():
            if node_comms[source] & node_comms[target]:
                internal += 1

        edges = set(self.graph.edges())
        reciprocal = sum(1 for u, v in edges if (v, u) in edges)

        weights = self._realised_weights(node_comms) if self.params.get('weighted') else {}

        return {
            'n_nodes': n_nodes,
            'n_edges': n_edges,
            'n_communities': len(self.ground_truth),
            'requested_mu': self.params.get('mu'),
            # the fraction of edges whose endpoints share no community
            'realised_mu': round(1 - internal / n_edges, 4) if n_edges else 0.0,
            'overlap_pct': round(100 * overlapping / labelled, 2) if labelled else 0.0,
            'mean_memberships': round(sum(memberships.values()) / labelled, 3) if labelled else 0.0,
            'max_memberships': max(memberships.values()) if memberships else 0,
            'min_community_size': min(sizes) if sizes else 0,
            'max_community_size': max(sizes) if sizes else 0,
            'mean_community_size': round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
            'mean_degree': round(n_edges / n_nodes, 2) if n_nodes else 0.0,
            'reciprocity_pct': round(100 * reciprocal / len(edges), 2) if edges else 0.0,
            'weighted': self.params.get('weighted', False),
            'unassigned_nodes': n_nodes - labelled,
            **weights,
        }

    def _realised_weights(self, node_comms: dict[int, set[int]]) -> dict[str, float]:
        """Return the weight channel's realized properties, for a weighted graph only.

        Returns:
            ``realised_weight_mu``, the external edges' share of total edge weight, and
            ``weight_contrast``, mean internal over mean external edge weight, when both kinds of edge exist.

        """
        internal_total = external_total = 0.0
        internal_count = external_count = 0
        for source, target, data in self.graph.edges(data=True):
            weight = float(data.get('weight', 1.0))
            if node_comms[source] & node_comms[target]:
                internal_total += weight
                internal_count += 1
            else:
                external_total += weight
                external_count += 1
        total = internal_total + external_total
        realised: dict[str, float] = {
            'realised_weight_mu': round(external_total / total, 4) if total else 0.0,
        }
        if internal_count and external_count and external_total:
            realised['weight_contrast'] = round(
                (internal_total / internal_count) / (external_total / external_count),
                4,
            )
        return realised


def _power_law_sequence(
    count: int,
    exponent: float,
    low: int,
    high: int,
    rng: random.Random,
) -> list[int]:
    """Draw `count` integers in [low, high] from P(k) ~ k^-exponent by inverse transform."""
    if low > high:
        msg = f'empty range [{low}, {high}]'
        raise ValueError(msg)
    if low == high:
        return [low] * count

    # the continuous inverse CDF of a bounded power law
    # then rounded
    values = []
    for _ in range(count):
        u = rng.random()
        if abs(exponent - 1.0) < _EXPONENT_ONE_TOLERANCE:
            value = low * (high / low) ** u
        else:
            power = 1.0 - exponent
            value = (low**power + u * (high**power - low**power)) ** (1.0 / power)
        values.append(min(high, max(low, round(value))))
    return values


def _community_sizes(
    slots: int,
    tau2: float,
    min_community: int,
    max_community: int,
    rng: random.Random,
) -> list[int]:
    """Draw community sizes summing to exactly `slots`, all within the requested bounds.

    Raises:
        ValueError: if the slots cannot be divided into communities within the bounds.

    """
    sizes: list[int] = []
    while sum(sizes) + min_community <= slots:
        sizes.append(_power_law_sequence(1, tau2, min_community, max_community, rng)[0])
    if not sizes:
        msg = f'{slots} membership slots cannot fill one community of at least {min_community} nodes'
        raise ValueError(msg)

    # trim the last draw's overshoot off the largest communities
    # never below `min_community`
    while sum(sizes) > slots:
        excess = sum(sizes) - slots
        largest = max(range(len(sizes)), key=lambda i: sizes[i])
        if sizes[largest] - min_community <= 0:
            sizes.pop(largest)
            continue
        sizes[largest] -= min(excess, sizes[largest] - min_community)

    # spread the remainder one unit at a time
    # skip communities already at the cap
    remainder = slots - sum(sizes)
    index = 0
    while remainder > 0:
        candidates = [i for i in range(len(sizes)) if sizes[i] < max_community]
        if not candidates:
            size = min(remainder, max_community)
            if size < min_community:
                msg = (
                    f'every community is at max_community = {max_community}, and the {remainder} slots left '
                    f'cannot fill one of at least {min_community} nodes'
                )
                raise ValueError(msg)
            sizes.append(size)
            remainder -= size
            continue
        pick = candidates[index % len(candidates)]
        sizes[pick] += 1
        remainder -= 1
        index += 1
    return sizes


def _assign_communities(
    n_nodes: int,
    sizes: list[int],
    on: int,
    om: int,
    rng: random.Random,
) -> dict[int, list[int]]:
    """Place `on` nodes in `om` communities each and the rest in exactly one."""
    nodes = list(range(n_nodes))
    rng.shuffle(nodes)
    overlapping = set(nodes[:on])

    communities: dict[int, list[int]] = {index: [] for index in range(len(sizes))}
    capacity = dict(enumerate(sizes))

    for node in nodes:
        wanted = om if node in overlapping else 1
        # fill the emptiest communities first
        candidates = sorted(communities, key=lambda c: capacity[c] - len(communities[c]), reverse=True)
        placed = 0
        for comm in candidates:
            if placed == wanted:
                break
            if len(communities[comm]) >= capacity[comm] or node in communities[comm]:
                continue
            communities[comm].append(node)
            placed += 1

    return {c: members for c, members in communities.items() if members}


def _wire(  # noqa: PLR0913
    stub_out: dict[int, int],
    stub_in: dict[int, int],
    allowed: list[int],
    graph: nx.DiGraph,
    rng: random.Random,
    *,
    forbid_same_community: dict[int, set[int]] | None = None,
) -> None:
    """Match out-stubs to in-stubs amongst `allowed`, skipping self-loops and duplicates.

    A stub still unmatched after the last pass is dropped, so realized degrees can fall short of
    the drawn ones.
    """
    sources = [node for node in allowed for _ in range(stub_out.get(node, 0))]
    targets = [node for node in allowed for _ in range(stub_in.get(node, 0))]
    if not sources or not targets:
        return

    # retry the unplaced stubs
    for _ in range(_WIRE_ROUNDS):
        if not sources or not targets:
            break
        rng.shuffle(sources)
        rng.shuffle(targets)
        leftover_sources: list[int] = []
        leftover_targets: list[int] = []
        for source, target in zip(sources, targets, strict=False):
            if source == target or graph.has_edge(source, target):
                leftover_sources.append(source)
                leftover_targets.append(target)
                continue
            if forbid_same_community is not None:
                shared = forbid_same_community.get(source, set()) & forbid_same_community.get(target, set())
                if shared:
                    leftover_sources.append(source)
                    leftover_targets.append(target)
                    continue
            graph.add_edge(source, target)
        if len(leftover_sources) == len(sources):
            break  # a whole round placed nothing, so the rest are unplaceable
        sources, targets = leftover_sources, leftover_targets


def _stub_budgets(  # noqa: PLR0913
    n_nodes: int,
    mu: float,
    out_degrees: list[int],
    in_degrees: list[int],
    node_comms: dict[int, set[int]],
    communities: dict[int, list[int]],
) -> tuple[dict[int, dict[int, int]], dict[int, dict[int, int]], dict[int, int], dict[int, int]]:
    """Split every node's degree into per-community internal stubs and one external pool."""
    internal_out: dict[int, dict[int, int]] = defaultdict(dict)
    internal_in: dict[int, dict[int, int]] = defaultdict(dict)
    external_out: dict[int, int] = {}
    external_in: dict[int, int] = {}

    for node in range(n_nodes):
        comms = sorted(node_comms.get(node, ()))
        k_out, k_in = out_degrees[node], in_degrees[node]
        ext_out, ext_in = round(mu * k_out), round(mu * k_in)
        external_out[node], external_in[node] = ext_out, ext_in
        if not comms:
            continue
        share_out, share_in = (k_out - ext_out) // len(comms), (k_in - ext_in) // len(comms)
        for comm in comms:
            room = len(communities[comm]) - 1
            internal_out[comm][node] = min(share_out, room)
            internal_in[comm][node] = min(share_in, room)

    return internal_out, internal_in, external_out, external_in


def _assign_weights(  # noqa: PLR0913
    graph: nx.DiGraph,
    node_comms: dict[int, set[int]],
    weight_mu: float,
    exponent: float | None,
    rng: random.Random,
    sample: list[float] | None = None,
) -> None:
    """Give edges weights that carry community signal, controlled by `weight_mu`.

    A base weight drawn from the power law is scaled by `2 (1 - weight_mu)` on an edge inside a
    shared community and by `2 weight_mu` on any other, an expected contrast of
    `(1 - weight_mu) / weight_mu`. At 0.5 the weights carry no signal and above it the signal
    inverts, and both warn. With `exponent` None the base weight is 1.0 and no random number is
    drawn. With `sample` the weights are tilted instead (:func:`_assign_tilted_weights`).
    """
    if weight_mu >= _WEIGHT_MU_SIGNAL_LIMIT:
        inverted = weight_mu > _WEIGHT_MU_SIGNAL_LIMIT
        warnings.warn(
            f'weight_mu={weight_mu} puts {"more" if inverted else "as much"} weight on '
            f'external edges as on internal ones, so the weights carry '
            f'{"an inverted" if inverted else "no"} community signal. A weighted method '
            f'evaluated on this graph is being asked to find structure that is not in the '
            f'weights. Use weight_mu < {_WEIGHT_MU_SIGNAL_LIMIT}.',
            stacklevel=2,
        )
    if sample is not None:
        _assign_tilted_weights(graph, node_comms, weight_mu, sample, rng)
        return
    internal_scale = 2.0 * (1.0 - weight_mu)
    external_scale = 2.0 * weight_mu
    for source, target in graph.edges():
        base = 1.0 if exponent is None else _power_law_sequence(1, exponent, 1, 100, rng)[0] / 10.0
        shared = node_comms.get(source, set()) & node_comms.get(target, set())
        scale = internal_scale if shared else external_scale
        graph[source][target]['weight'] = round(max(base * scale, 0.01), 3)


def _assign_tilted_weights(
    graph: nx.DiGraph,
    node_comms: dict[int, set[int]],
    weight_mu: float,
    sample: list[float],
    rng: random.Random,
) -> None:
    """Draw weights from an empirical sample, tilted towards larger values inside communities.

    Each edge draws two values from `sample`. An internal edge keeps the larger with probability
    `1 - weight_mu`, and an external edge the smaller with the same probability, so every weight is
    a value of the sample and `weight_mu = 0.5` carries no signal.
    """
    keep_high = 1.0 - weight_mu
    for source, target in graph.edges():
        first, second = rng.choice(sample), rng.choice(sample)
        high, low = max(first, second), min(first, second)
        shared = node_comms.get(source, set()) & node_comms.get(target, set())
        tilt = rng.random() < keep_high
        weight = (high if tilt else low) if shared else (low if tilt else high)
        graph[source][target]['weight'] = float(weight)


_DEFAULT_WEIGHT_EXPONENT = 1.5

# topologies that `generate_lfr` can build
TOPOLOGIES = ('planted', 'random')

# degree-preserving swaps per edge
# when the topology is randomized
_SWAPS_PER_EDGE = 10


def _randomise_topology(graph: nx.DiGraph, rng: random.Random) -> int:
    """Rewire every edge by directed double-edge swaps, keeping each node's in- and out-degree.

    A swap takes `a -> b` and `c -> d` to `a -> d` and `c -> b`, and one that would create a
    self-loop or a duplicate edge is rejected.

    Returns:
        The number of swaps made.

    """
    edges = list(graph.edges())
    target = _SWAPS_PER_EDGE * len(edges)
    done = tries = 0
    while done < target and tries < 20 * target:
        tries += 1
        i, j = rng.randrange(len(edges)), rng.randrange(len(edges))
        (a, b), (c, d) = edges[i], edges[j]
        if len({a, b, c, d}) < 4 or graph.has_edge(a, d) or graph.has_edge(c, b):  # noqa: PLR2004
            continue
        graph.remove_edge(a, b)
        graph.remove_edge(c, d)
        graph.add_edge(a, d)
        graph.add_edge(c, b)
        edges[i], edges[j] = (a, d), (c, b)
        done += 1
    return done


def _add_reciprocal_edges(graph: nx.DiGraph, reciprocity: float, rng: random.Random) -> None:
    """Give each edge a reverse partner with probability `reciprocity`, drawing only when it is set."""
    if reciprocity > 0:
        for source, target in list(graph.edges()):
            if rng.random() < reciprocity and not graph.has_edge(target, source):
                graph.add_edge(target, source)


def _check_topology(topology: str, *, weighted: bool) -> str:
    """Return `topology` if `generate_lfr` can build it with this weighting.

    Raises:
        ValueError: for an unknown topology, or a random one with no weights to carry the cover.

    """
    if topology not in TOPOLOGIES:
        msg = f'topology must be one of {TOPOLOGIES}, got {topology!r}'
        raise ValueError(msg)
    if topology == 'random' and not weighted:
        msg = (
            'a random topology with no weights has no planted structure anywhere, topology="random" needs weighted=True'
        )
        raise ValueError(msg)
    return topology


def _validate(  # noqa: PLR0913
    n_nodes: int,
    mu: float,
    on: int,
    om: int,
    average_degree: float,
    max_degree: int | None,
    max_community: int,
) -> int:
    """Check the parameter set is satisfiable and return the effective `max_degree`."""
    if not 0.0 <= mu <= 1.0:
        msg = f'mu must be in [0, 1], got {mu}'
        raise ValueError(msg)
    if on > n_nodes:
        msg = f'on ({on}) cannot exceed n_nodes ({n_nodes})'
        raise ValueError(msg)
    if on and om < _MIN_OVERLAPPING_MEMBERSHIPS:
        msg = f'om must be at least 2 for overlapping nodes, got {om}'
        raise ValueError(msg)

    # by default 3x the mean degree
    max_degree = max_degree or int(3 * average_degree)
    largest_internal = (1.0 - mu) * max_degree
    if largest_internal > max_community - 1:
        warnings.warn(
            f'max_degree {max_degree} with mu {mu} needs up to {largest_internal:.0f} internal '
            f'neighbours, but the largest community holds {max_community - 1}. Internal stubs '
            f'will be capped and realised mu will exceed {mu}. Lower max_degree or raise '
            f'max_community.',
            stacklevel=3,
        )
    return max_degree


def generate_lfr(  # noqa: PLR0913
    n_nodes: int = 1000,
    tau1: float = 2.0,
    tau2: float = 1.5,
    mu: float = 0.2,
    average_degree: float = 15.0,
    max_degree: int | None = None,
    min_community: int = 30,
    max_community: int = 100,
    on: int = 0,
    om: int = 2,
    reciprocity: float = 0.0,
    weighted: bool = False,  # noqa: FBT001
    weight_exponent: float | None = 1.5,  # _DEFAULT_WEIGHT_EXPONENT
    weight_mu: float | None = None,
    weight_sample: list[float] | None = None,
    weight_sample_name: str | None = None,
    topology: str = 'planted',
    seed: int = 42,
) -> LFRBenchmark:
    """Generate a directed benchmark graph with planted overlapping communities.

    The construction of Lancichinetti, Fortunato, and Radicchi (2008), in the directed, weighted,
    and overlapping form of Lancichinetti and Fortunato (2009). Edges are wired by stub matching,
    not by the reference implementation's rewiring, so the realized mixing can differ from `mu`
    and is reported by `describe()['realised_mu']`.

    Arguments:
        n_nodes: Number of nodes.
        tau1: Power-law exponent of the degree distribution.
        tau2: Power-law exponent of the community sizes.
        mu: Target fraction of each node's edges that leave its own communities.
        average_degree: Mean out-degree, which is also the mean in-degree.
        max_degree: Largest degree, by default `3 * average_degree`. Its internal share
            `(1 - mu) * max_degree` must fit inside `max_community`, or mu cannot be met.
        min_community: Smallest planted community.
        max_community: Largest planted community.
        on: Number of nodes in more than one community.
        om: Number of communities each of the `on` nodes belongs to.
        reciprocity: Fraction of edges given a reverse partner afterwards.
        weighted: Whether every edge carries a `weight`.
        weight_exponent: Power-law exponent of the base weights, or None for no spread within
            internal or external edges.
        weight_mu: Contrast parameter of the weights, independent of `mu`, by default 0.3. At 0.5
            or above it carries no signal or an inverted one, and warns. Recorded in `params` as
            the value used, and as None on an unweighted graph.
        weight_sample: Empirical weights to draw from, tilted towards larger values inside
            communities, in place of the power law.
        weight_sample_name: Name of the sample, recorded in `params` with its size in place of
            its values.
        topology: `'planted'` (LFR's own) or `'random'`, which rewires every edge by
            degree-preserving swaps before the weights are drawn, so that the cover survives
            only in the weights. Recorded in `params` only when not the default.
        seed: Seed for a local RNG, so that the global random state is untouched.

    Returns:
        An :class:`LFRBenchmark` carrying the graph, the planted cover, and the parameters.

    """
    max_degree = _validate(n_nodes, mu, on, om, average_degree, max_degree, max_community)
    rng = random.Random(seed)
    min_degree = max(1, int(average_degree / 4))

    # community sizes
    # drawn until every membership slot is covered
    slots_needed = n_nodes + on * (om - 1)
    sizes = _community_sizes(slots_needed, tau2, min_community, max_community, rng)
    communities = _assign_communities(n_nodes, sizes, on, om, rng)

    node_comms: dict[int, set[int]] = defaultdict(set)
    for comm, members in communities.items():
        for node in members:
            node_comms[node].add(comm)

    # in- and out-degrees share one distribution but are permuted independently
    degrees = _power_law_sequence(n_nodes, tau1, min_degree, max_degree, rng)
    scale = average_degree / (sum(degrees) / n_nodes)
    degrees = [max(1, round(d * scale)) for d in degrees]
    out_degrees = degrees[:]
    in_degrees = degrees[:]
    rng.shuffle(in_degrees)

    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_nodes))

    internal_out, internal_in, external_out, external_in = _stub_budgets(
        n_nodes,
        mu,
        out_degrees,
        in_degrees,
        node_comms,
        communities,
    )

    for comm, members in communities.items():
        _wire(internal_out[comm], internal_in[comm], members, graph, rng)

    # an external edge must not join two nodes that share a community (or it would count as internal)
    _wire(external_out, external_in, list(range(n_nodes)), graph, rng, forbid_same_community=dict(node_comms))

    _add_reciprocal_edges(graph, reciprocity, rng)
    if _check_topology(topology, weighted=weighted) == 'random':
        _randomise_topology(graph, rng)

    # resolve the default once and record the value the weights were drawn with
    used_weight_mu = (_DEFAULT_WEIGHT_MU if weight_mu is None else weight_mu) if weighted else None
    if weighted:
        assert used_weight_mu is not None
        _assign_weights(graph, node_comms, used_weight_mu, weight_exponent, rng, sample=weight_sample)
    elif weight_sample is not None:
        msg = 'a weight sample was given for an unweighted graph'
        raise ValueError(msg)

    params = {
        'n_nodes': n_nodes,
        'tau1': tau1,
        'tau2': tau2,
        'mu': mu,
        'average_degree': average_degree,
        'max_degree': max_degree,
        'min_community': min_community,
        'max_community': max_community,
        'on': on,
        'om': om,
        'reciprocity': reciprocity,
        'weighted': weighted,
        'weight_mu': used_weight_mu,
        'seed': seed,
        'generator': 'coverchecks.benchmarks.lfr',
    }
    # recorded only when not the default
    params.update(
        {
            key: value
            for key, value, default in (
                ('topology', topology, 'planted'),
                (
                    'weight_exponent',
                    weight_exponent if weighted else _DEFAULT_WEIGHT_EXPONENT,
                    _DEFAULT_WEIGHT_EXPONENT,
                ),
            )
            if value != default
        }
    )
    if weight_sample is not None:
        # the sample is named, not stored
        params.update(
            weight_distribution='empirical',
            weight_sample_name=weight_sample_name,
            weight_sample_size=len(weight_sample),
        )
    return LFRBenchmark(graph=graph, ground_truth=communities, params=params)


LFR_DIR = 'lfr-benchmarks'
# the directory for the suites of 10,000 and 50,000 nodes
LFR_LARGE_DIR = 'lfr-large'


def load_lfr(path: str | Path) -> LFRBenchmark:
    """Read a benchmark written by :meth:`LFRBenchmark.save`."""
    with gzip.open(Path(path), 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)

    graph = nx.DiGraph()
    if payload.get('weighted'):
        graph.add_weighted_edges_from((u, v, w) for u, v, w in payload['edges'])
    else:
        graph.add_edges_from((u, v) for u, v in payload['edges'])
    # isolated nodes carry no edges
    # so they are restored from the planted cover
    for members in payload['ground_truth'].values():
        graph.add_nodes_from(members)

    return LFRBenchmark(
        graph=graph,
        ground_truth={int(k): v for k, v in payload['ground_truth'].items()},
        params=payload.get('params', {}),
    )
