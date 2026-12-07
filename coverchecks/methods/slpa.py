"""SLPA implementation and utilities."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import igraph as ig
import leidenalg
import networkx as nx

from coverchecks.metrics.cluster_stats import cover_shape
from coverchecks.metrics.covers import comms_dict_to_nodes, nodes_to_comms_dict

# seed of the Leiden split of oversized communities
# kept apart from `random_seed` so that only propagation varies
_SPLIT_SEED = 42


def compute_dlpa_edge_weight(
    source: Any,
    target: Any,
    graph: nx.Graph | nx.DiGraph,
) -> float:
    """Return the DLPA weight of an edge (Li 2019).

    The weight of an edge from i to j is w_ij = 1 - (k_i^out * k_j^in) / (k_i * k_j).

    Arguments:
        source: Source node ID.
        target: Target node ID.
        graph: NetworkX graph. An undirected one gives every edge weight 1.

    Returns:
        The weight, in [0, 1].

    """
    if not graph.is_directed():
        return 1.0

    k_source_out = graph.out_degree(source)  # ty: ignore[missing-attribute]
    k_target_in = graph.in_degree(target)  # ty: ignore[missing-attribute]
    k_source = graph.degree(source)
    k_target = graph.degree(target)

    if k_source == 0 or k_target == 0:
        return 0.0

    weight = 1.0 - (k_source_out * k_target_in) / (k_source * k_target)

    return float(max(0.0, weight))


def slpa(  # noqa: C901, PLR0913
    graph: nx.Graph | nx.DiGraph,
    max_iterations: int = 100,
    threshold: float = 0.1,
    min_community_size: int | None = 6,
    max_community_size: int | None = 200,
    target_size_range: tuple[int, int] | None = (12, 100),
    use_dlpa_weights: bool = False,  # noqa: FBT001
    grouping: str = 'label',
    drop_nested: bool = False,  # noqa: FBT001
    diagnostics: dict[str, float] | None = None,
    random_seed: int = 42,
) -> dict[int, list[Any]]:
    """Run Speaker-Listener Label Propagation (Xie, Szymanski & Liu 2011) on a directed or undirected graph.

    Each iteration appends to every node's memory the label uttered most by its speakers. After `max_iterations`
    the labels holding at least `threshold` of a node's memory become its communities, so at most
    `floor(1/threshold)` are kept. The size constraints act only after propagation.

    Arguments:
        graph: NetworkX graph. A directed one propagates along in-edges, an undirected one along every edge. A
            `'weight'` edge attribute, where present, weights the votes unless `use_dlpa_weights` is set, so an
            unweighted run strips it first.
        max_iterations: Iterations of propagation, each adding one label to every node's memory.
        threshold: Minimum share of a node's memory a label needs to be kept. A node with all its labels below
            it keeps its most frequent one.
        min_community_size: Minimum community size, or None to skip post-processing.
        max_community_size: Maximum community size, or None to skip post-processing.
        target_size_range: Preferred (min, max) community size, or None to skip post-processing.
        use_dlpa_weights: Weight each speaker's vote by the DLPA formula (Li 2019), not by the edge weights.
        grouping: `'label'` puts every carrier of a label in one community, and `'components'` splits each such
            group into its connected components, as published (:func:`split_cover_into_components`).
        drop_nested: Remove communities nested in others, as published (:func:`drop_nested_communities`).
        diagnostics: A dict, filled in place with `iterations_run` and the cover's shape before size
            post-processing (`pre_filter_*`, from :func:`~coverchecks.metrics.cluster_stats.cover_shape`).
        random_seed: Seed for a local RNG. The global `random` and `numpy.random` states are untouched.

    Returns:
        Community ID -> list of node IDs. With the size constraints, a node neighboured by no community with room
        is left uncovered. The constraints iterate sets of nodes, so with non-integer node IDs the cover reproduces
        from `random_seed` only under a fixed `PYTHONHASHSEED`.

    """
    if grouping not in ('label', 'components'):
        msg = f"grouping must be 'label' or 'components', got {grouping!r}"
        raise ValueError(msg)
    constrain_sizes = (
        min_community_size is not None and max_community_size is not None and target_size_range is not None
    )
    rng = random.Random(random_seed)
    directed = graph.is_directed()
    nodes = list(graph.nodes())

    weights: dict[tuple[Any, Any], float] = {}
    for source, target, data in graph.edges(data=True):
        weight = compute_dlpa_edge_weight(source, target, graph) if use_dlpa_weights else data.get('weight', 1.0)
        weights[(source, target)] = weight
        if not directed:
            weights[(target, source)] = weight

    speakers_of = {node: list(graph.predecessors(node)) if directed else list(graph.neighbors(node)) for node in nodes}  # ty: ignore[missing-attribute]

    # propagation
    memory: dict[Any, list[Any]] = {node: [node] for node in nodes}
    order = nodes[:]
    for _ in range(max_iterations):
        rng.shuffle(order)  # a fixed sweep order would bias propagation towards early nodes
        for listener in order:
            speakers = speakers_of[listener]
            if not speakers:
                continue

            heard: defaultdict[Any, float] = defaultdict(float)
            for speaker in speakers:
                # a uniform choice from the memory list draws each label in proportion to its frequency
                heard[rng.choice(memory[speaker])] += weights.get((speaker, listener), 1.0)

            loudest = max(heard.values())
            winners = [label for label, score in heard.items() if score == loudest]
            memory[listener].append(winners[0] if len(winners) == 1 else rng.choice(winners))

    # one post-hoc threshold over the accumulated memories
    communities: dict[Any, list[Any]] = {}
    for node, labels in memory.items():
        counts = Counter(labels)
        total = len(labels)
        kept = [label for label, count in counts.items() if count / total >= threshold]
        communities[node] = kept or [counts.most_common(1)[0][0]]

    comms_with_members = slpa_to_comms_dict(communities)

    # the published grouping rules, off by default
    if grouping == 'components':
        comms_with_members = split_cover_into_components(comms_with_members, graph)
    if drop_nested:
        comms_with_members = drop_nested_communities(comms_with_members)

    if diagnostics is not None:
        diagnostics.update(cover_shape(comms_with_members, 'pre_filter'))
        # SLPA has no convergence criterion
        # so it always runs `max_iterations`
        diagnostics['iterations_run'] = float(max_iterations)

    if constrain_sizes:
        return _post_process_size_constraints(
            comms_with_members,
            graph,
            min_community_size,
            max_community_size,
            target_size_range,
        )
    return comms_with_members


def split_cover_into_components(
    cover: Mapping[Any, Sequence[Any]],
    graph: nx.Graph | nx.DiGraph,
) -> dict[int, list[Any]]:
    """Split every community into the connected components it induces.

    This is SLPA's published grouping rule (Xie, Szymanski & Liu 2011). On a directed graph the components are
    weakly connected, and a member with no edge into its community becomes a singleton. Community IDs are
    reassigned, and components and members are sorted by `repr`, so the output does not vary with `PYTHONHASHSEED`.

    Arguments:
        cover: Community ID -> list of node IDs.
        graph: The graph described by the cover.

    Returns:
        Community ID -> list of node IDs, every community inducing a connected subgraph.

    """
    connected = nx.weakly_connected_components if graph.is_directed() else nx.connected_components
    split: dict[int, list[Any]] = {}
    next_id = 0
    for comm_id in sorted(cover, key=repr):
        members = cover[comm_id]
        subgraph = graph.subgraph(members)
        pieces = sorted((sorted(piece, key=repr) for piece in connected(subgraph)), key=lambda p: repr(p[0]))
        # a member absent from the graph stays covered, as a singleton
        missing = [[node] for node in sorted(members, key=repr) if node not in subgraph]
        for piece in pieces + missing:
            split[next_id] = piece
            next_id += 1
    return split


def drop_nested_communities(cover: dict[int, list[Any]]) -> dict[int, list[Any]]:
    """Remove every community with members forming a subset of another's.

    Nesting is tested against single communities, not unions. Of exact duplicates, the one
    with the ID sorting first under `repr` survives.

    Arguments:
        cover: Community ID -> list of node IDs.

    Returns:
        The cover without nested communities, surviving ids unchanged.

    """
    member_sets = {comm_id: set(members) for comm_id, members in cover.items()}
    comms_of: defaultdict[Any, set[int]] = defaultdict(set)
    for comm_id, members in member_sets.items():
        for node in members:
            comms_of[node].add(comm_id)

    def survives(comm_id: int) -> bool:
        members = member_sets[comm_id]
        if not members:
            return False  # an empty community is nested in any other
        candidates = set.intersection(*(comms_of[node] for node in members)) - {comm_id}
        return not any(
            len(member_sets[other]) > len(members)
            or (len(member_sets[other]) == len(members) and repr(other) < repr(comm_id))
            for other in candidates
        )

    return {comm_id: members for comm_id, members in cover.items() if survives(comm_id)}


def _post_process_size_constraints(  # noqa: C901, PLR0912
    communities: dict[int, list[Any]],
    graph: nx.Graph | nx.DiGraph,
    min_size: int,
    max_size: int,
    target_range: tuple[int, int],
) -> dict[int, list[Any]]:
    """Enforce size constraints on SLPA communities by merging, splitting, and filtering.

    Arguments:
        communities: Community ID -> list of node IDs, modified in place.
        graph: NetworkX graph.
        min_size: Minimum community size (smaller ones are merged or removed).
        max_size: Maximum community size (larger ones are split).
        target_range: Preferred size range, of which only the upper end is used, as the split size.

    Returns:
        Community ID -> list of node IDs after the constraints are applied.

    """
    valid_communities = _merge_small_communities(communities, graph, min_size)

    # split the oversized communities
    split_communities = {}
    next_comm_id = max(valid_communities.keys()) + 1 if valid_communities else 0

    for comm_id, members in valid_communities.items():
        if len(members) <= max_size:
            split_communities[comm_id] = members
        else:
            subcommunities = _split_large_community(
                members,
                graph,
                target_range[1],
            )

            for subcomm_members in subcommunities:
                if len(subcomm_members) >= min_size:
                    split_communities[next_comm_id] = subcomm_members
                    next_comm_id += 1

    new_communities = defaultdict(list)
    for comm_id, members in split_communities.items():
        for node in members:
            new_communities[node].append(comm_id)

    # place each node that lost every community
    orphaned_nodes = []
    for node in graph.nodes():
        if node not in new_communities or not new_communities[node]:
            best_comm = _find_best_community_for_node(
                node,
                new_communities,
                split_communities,
                max_size,
                graph,
            )
            if best_comm is not None:
                new_communities[node] = [best_comm]
                split_communities[best_comm].append(node)
            else:
                orphaned_nodes.append(node)

    # place each remaining orphan in the smallest community with room
    if orphaned_nodes:
        for node in orphaned_nodes:
            placed = False
            # re-sorted per node, since each placement changes the sizes
            sorted_comms = sorted(split_communities.items(), key=lambda x: len(x[1]))

            for comm_id, _members in sorted_comms:
                if len(split_communities[comm_id]) < max_size:
                    new_communities[node] = [comm_id]
                    split_communities[comm_id].append(node)
                    placed = True
                    break

            # no community has room, so a singleton
            # possibly removed by the size filter below
            if not placed:
                new_communities[node] = [next_comm_id]
                split_communities[next_comm_id] = [node]
                next_comm_id += 1

    # drop the communities below min_size
    final_communities = nodes_to_comms_dict(dict(new_communities))

    filtered_communities = {
        comm_id: members for comm_id, members in final_communities.items() if len(members) >= min_size
    }

    # the nodes left without a community by the filter
    removed_nodes = set()
    for node in graph.nodes():
        if node not in new_communities or all(comm_id not in filtered_communities for comm_id in new_communities[node]):
            removed_nodes.add(node)

    # each joins the community holding most of its neighbours that has room, or stays uncovered
    if removed_nodes:
        for node in removed_nodes:
            neighbor_comms: Counter[int] = Counter()
            for neighbor in graph.neighbors(node):
                for comm_id in new_communities.get(neighbor, []):
                    if comm_id in filtered_communities:
                        neighbor_comms[comm_id] += 1

            if neighbor_comms:
                for best_comm, _count in neighbor_comms.most_common():
                    if len(filtered_communities[best_comm]) < max_size:
                        filtered_communities[best_comm].append(node)
                        break

    return filtered_communities


def _leiden_partition(subgraph: nx.Graph | nx.DiGraph) -> list[list[Any]]:
    """Partition a subgraph by modularity with Leiden, returning lists of node IDs.

    Edge direction is kept, and edge weights are ignored.

    Arguments:
        subgraph: The induced subgraph of one oversized community.

    Returns:
        List of communities, each a list of node IDs. Nodes with no edges come back as singletons.

    """
    nodes = list(subgraph.nodes())
    if len(nodes) < 2:  # noqa: PLR2004
        return [nodes] if nodes else []

    index = {node: i for i, node in enumerate(nodes)}
    # self-loops left out
    edges = [(index[u], index[v]) for u, v in subgraph.edges() if u != v]

    graph = ig.Graph(n=len(nodes), edges=edges, directed=subgraph.is_directed())
    partition = leidenalg.find_partition(
        graph,
        leidenalg.ModularityVertexPartition,
        seed=_SPLIT_SEED,
    )
    return [[nodes[i] for i in part] for part in partition]


def _split_large_community(
    members: Sequence[Any],
    graph: nx.Graph | nx.DiGraph,
    target_size: int,
) -> list[list[Any]]:
    """Split a large community with Leiden, halving any piece still above `target_size`.

    Arguments:
        members: Node IDs in the community.
        graph: NetworkX graph.
        target_size: Largest size a subcommunity may keep.

    Returns:
        List of lists of node IDs, one per subcommunity of at least two members.

    """
    members_list = list(members)
    subgraph = graph.subgraph(members_list)

    communities = [set(c) for c in _leiden_partition(subgraph)]

    # halve the largest piece until none exceeds target_size
    while any(len(c) > target_size for c in communities):
        largest_idx = max(range(len(communities)), key=lambda i: len(communities[i]))
        largest = communities.pop(largest_idx)

        largest_list = list(largest)
        mid = len(largest_list) // 2
        communities.extend(
            [
                set(largest_list[:mid]),
                set(largest_list[mid:]),
            ],
        )

    return [list(c) for c in communities if len(c) >= 2]  # noqa: PLR2004


def _find_best_community_for_node(
    node: Any,
    node_communities: Mapping[Any, Sequence[int]],
    community_members: Mapping[int, Sequence[Any]],
    max_size: int,
    graph: nx.Graph | nx.DiGraph,
) -> int | None:
    """Return the community holding most of a node's neighbours that is below `max_size`.

    Arguments:
        node: Node ID.
        node_communities: Node -> list of community IDs.
        community_members: Community ID -> list of members.
        max_size: Maximum allowed community size.
        graph: NetworkX graph.

    Returns:
        The community ID, or None if no suitable community is found.

    """
    neighbors = list(graph.neighbors(node))
    if not neighbors:
        return None

    neighbor_communities: Counter[int] = Counter()
    for neighbor in neighbors:
        for comm in node_communities.get(neighbor, []):
            neighbor_communities[comm] += 1

    if not neighbor_communities:
        return None

    for comm, _count in neighbor_communities.most_common():
        if len(community_members.get(comm, set())) < max_size:
            return comm

    return None


def _merge_small_communities(  # noqa: C901, PLR0912
    communities: dict[int, list[Any]],
    graph: nx.Graph | nx.DiGraph,
    min_size: int = 2,
) -> dict[int, list[Any]]:
    """Merge each undersized community into the community it is most bound to.

    A candidate's score is the number of edges the community sends it times its own size.

    Arguments:
        communities: Community ID -> list of node IDs, modified in place.
        graph: NetworkX graph.
        min_size: Minimum community size.

    Returns:
        The communities with the small ones merged.

    """
    node_to_comms = comms_dict_to_nodes(communities)

    small_communities = [comm for comm, members in communities.items() if len(members) < min_size]

    if not small_communities:
        return communities

    for small_comm in small_communities:
        if small_comm not in communities:
            # already merged into another
            continue

        small_members = communities[small_comm]

        connections: Counter[int] = Counter()
        for member in small_members:
            for neighbor in graph.neighbors(member):
                for comm in node_to_comms.get(neighbor, []):
                    if comm != small_comm and comm in communities:
                        # size-weighted
                        weight = len(communities[comm])
                        connections[comm] += weight

        if connections:
            target_comm = connections.most_common(1)[0][0]
        else:
            # no edge to another community, so the smallest one of at least min_size
            larger_comms = [c for c in communities if c != small_comm and len(communities[c]) >= min_size]
            if larger_comms:
                target_comm = min(larger_comms, key=lambda c: len(communities[c]))
            else:
                # failing that, another undersized one
                other_small = [c for c in communities if c != small_comm and len(communities[c]) < min_size]
                if other_small:
                    target_comm = other_small[0]
                else:
                    # left for the size filter to remove
                    continue

        for member in small_members:
            if small_comm in node_to_comms[member]:
                node_to_comms[member].remove(small_comm)
            if target_comm not in node_to_comms[member]:
                node_to_comms[member].append(target_comm)

        for member in small_members:
            if member not in communities[target_comm]:
                communities[target_comm].append(member)
        del communities[small_comm]

    return communities


def slpa_to_comms_dict(communities: Mapping[Any, Sequence[Any]]) -> dict[int, list[Any]]:
    """Convert node -> labels to community ID -> members, numbering labels in order of appearance.

    Arguments:
        communities: Node ID -> list of community labels.

    Returns:
        Dict mapping community ID -> list of node IDs.

    """
    comms_with_members: dict[int, list[Any]] = {}
    comm_counter = 0

    label_to_id = {}

    for node, comms in communities.items():
        for comm_label in comms:
            if comm_label not in label_to_id:
                label_to_id[comm_label] = comm_counter
                comm_counter += 1

            comm_id = label_to_id[comm_label]
            if comm_id not in comms_with_members:
                comms_with_members[comm_id] = []
            if node not in comms_with_members[comm_id]:
                comms_with_members[comm_id].append(node)

    return comms_with_members
