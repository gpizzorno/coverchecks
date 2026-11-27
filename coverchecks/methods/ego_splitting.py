"""Ego-splitting (Epasto, Lattanzi & Paes Leme 2017) on directed, weighted graphs, with Leiden as the partitioner."""

from __future__ import annotations

from typing import Any

import igraph as ig
import leidenalg
import networkx as nx

# fixed seed of every ego-net's Leiden partition
# so the cover does not depend on node order
_LOCAL_SEED = 42


def _leiden(
    graph: nx.Graph | nx.DiGraph,
    resolution: float,
    seed: int,
    weight: str | None = None,
) -> list[list[Any]]:
    """Partition with Leiden, returning lists of original node ids."""
    nodes = list(graph.nodes())
    if len(nodes) < 2:  # noqa: PLR2004
        return [nodes] if nodes else []
    index = {node: i for i, node in enumerate(nodes)}
    edges = [(index[u], index[v]) for u, v in graph.edges() if u != v]
    igraph_graph = ig.Graph(n=len(nodes), edges=edges, directed=graph.is_directed())
    weights = None
    if weight is not None:
        weights = [data.get(weight, 1.0) for u, v, data in graph.edges(data=True) if u != v]
        igraph_graph.es['weight'] = weights
    partition = leidenalg.find_partition(
        igraph_graph,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=resolution,
        weights=weights,
        seed=seed,
    )
    return [[nodes[i] for i in part] for part in partition if part]


def _ego_clusters(
    graph: nx.Graph | nx.DiGraph,
    node: Any,
    local: str,
    weight: str | None,
) -> list[set[Any]]:
    """Partition `node`'s neighbourhood, each part becoming one persona of `node`."""
    if graph.is_directed():
        neighbours = set(graph.predecessors(node)) | set(graph.successors(node))  # ty: ignore[missing-attribute]
    else:
        neighbours = set(graph.neighbors(node))
    neighbours.discard(node)
    if not neighbours:
        return []

    ego = graph.subgraph(neighbours)
    if local == 'components':
        # Epasto's simplest local algorithm, with undirected connectivity
        undirected = ego.to_undirected() if ego.is_directed() else ego
        return [set(c) for c in nx.connected_components(undirected)]
    return [set(c) for c in _leiden(ego, 1.0, _LOCAL_SEED, weight)]


def _persona_graph(
    graph: nx.Graph | nx.DiGraph,
    local: str,
    weight: str | None,
) -> tuple[nx.Graph | nx.DiGraph, dict[int, Any]]:
    """Build the persona graph and the persona -> original-node map.

    Each node contributes one persona per cluster of its ego-net, and an edge ``u -> v`` is
    rewired to ``persona_of_u_covering_v -> persona_of_v_covering_u``. Both lookups always resolve, so a
    missing persona raises KeyError, with no fallback by design.
    """
    lookup: dict[Any, dict[Any, int]] = {}
    owner: dict[int, Any] = {}
    next_id = 0
    for node in graph.nodes():
        lookup[node] = {}
        for cluster in _ego_clusters(graph, node, local, weight):
            for neighbour in cluster:
                lookup[node][neighbour] = next_id
            owner[next_id] = node
            next_id += 1

    persona_graph: nx.Graph | nx.DiGraph = nx.DiGraph() if graph.is_directed() else nx.Graph()
    persona_graph.add_nodes_from(owner)
    for source, target, data in graph.edges(data=True):
        if source == target:
            continue
        p_source, p_target = lookup[source][target], lookup[target][source]
        if weight is not None:
            persona_graph.add_edge(p_source, p_target, weight=data.get(weight, 1.0))
        else:
            persona_graph.add_edge(p_source, p_target)
    return persona_graph, owner


def ego_split(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    local: str = 'components',
    resolution: float = 1.0,
    min_community_size: int = 3,
    weight: str | None = None,
    seed: int = 42,
) -> dict[int, list[Any]]:
    """Return community ID -> members.

    Arguments:
        graph: NetworkX graph. Direction and weights are preserved end to end.
        local: Ego-net clustering, ``'components'`` (Epasto's original) or ``'leiden'``,
            which splits dense ego-nets further.
        resolution: Resolution for the global Leiden partition of the persona graph.
        min_community_size: Communities below this are dropped.
        weight: Edge attribute to use as weight, or None to treat the graph as unweighted.
        seed: Seed for the global partition.

    Returns:
        Community ID -> list of node IDs.

    """
    if local not in {'components', 'leiden'}:
        msg = f"local must be 'components' or 'leiden', got {local!r}"
        raise ValueError(msg)

    persona_graph, owner = _persona_graph(graph, local, weight)

    communities: dict[int, list[Any]] = {}
    for parts in _leiden(persona_graph, resolution, seed, weight):
        members = {owner[p] for p in parts}
        if len(members) >= min_community_size:
            # sorted by repr, since node IDs of mixed types are not comparable
            # and set order varies between processes
            communities[len(communities)] = sorted(members, key=repr)
    return communities


def ego_split_stats(
    graph: nx.Graph | nx.DiGraph,
    local: str = 'components',
    weight: str | None = None,
) -> dict[str, float]:
    """Return how far the persona graph blows up, without partitioning it.

    A ``personas_per_node`` near the mean degree means the ego-nets have no internal edges,
    and the cover will be shattered.
    """
    counts = [len(_ego_clusters(graph, node, local, weight)) for node in graph.nodes()]
    n_nodes = graph.number_of_nodes()
    total = sum(counts)
    # distinct neighbours
    # a reciprocated pair counts once
    undirected = graph.to_undirected(as_view=True) if graph.is_directed() else graph
    degree = (2 * undirected.number_of_edges() / n_nodes) if n_nodes else 0.0
    return {
        'n_nodes': float(n_nodes),
        'n_personas': float(total),
        'personas_per_node': total / n_nodes if n_nodes else 0.0,
        'max_personas': float(max(counts)) if counts else 0.0,
        'isolated_nodes': float(sum(1 for c in counts if c == 0)),
        'mean_degree': degree,
        # near 1.0 the ego-nets are edgeless
        # at 1/mean_degree no node is split
        'blowup_vs_degree': (total / n_nodes) / degree if degree else 0.0,
    }
