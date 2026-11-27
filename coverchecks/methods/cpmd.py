"""Directed clique percolation--CPMd--Palla, Farkas, Pollner, Derényi & Vicsek (2007)."""

from __future__ import annotations

import itertools
import weakref
from collections import defaultdict
from typing import Any

import igraph as ig
import networkx as nx

# the smallest k accepted
# at k = 2 a module is a connected component
MIN_K = 3

# each graph's directed cliques
_CLIQUE_CACHE: weakref.WeakKeyDictionary[nx.Graph, tuple[int, list[frozenset[int]], list[Any]]] = (
    weakref.WeakKeyDictionary()
)


def clear_cache() -> None:
    """Forget every cached clique enumeration, so that the next call is timed from cold."""
    _CLIQUE_CACHE.clear()


def _skeleton(graph: nx.Graph | nx.DiGraph) -> tuple[ig.Graph, list[Any], set[tuple[int, int]]]:
    """Return the undirected skeleton as an igraph, the node list, and the one-way arcs by index.

    An undirected input has no one-way arcs, so CPMd reduces to CPM.
    """
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    arcs = {(index[u], index[v]) for u, v in graph.edges() if u != v}
    if not graph.is_directed():
        arcs |= {(b, a) for a, b in arcs}
    edges = {(a, b) if a < b else (b, a) for a, b in arcs}
    one_way = {(a, b) for a, b in arcs if (b, a) not in arcs}
    return ig.Graph(n=len(nodes), edges=sorted(edges)), nodes, one_way


def _find_cycle(members: tuple[int, ...], one_way: set[tuple[int, int]]) -> list[int] | None:
    """Return the nodes of one directed cycle amongst `members`' one-way arcs, or None if there is none."""
    successors = {u: [v for v in members if (u, v) in one_way] for u in members}
    colour = dict.fromkeys(members, 0)  # 0 unvisited, 1 on the stack, 2 finished
    parent: dict[int, int] = {}
    for root in members:
        if colour[root]:
            continue
        colour[root] = 1
        stack = [(root, iter(successors[root]))]
        while stack:
            node, children = stack[-1]
            for child in children:
                if colour[child] == 0:
                    colour[child] = 1
                    parent[child] = node
                    stack.append((child, iter(successors[child])))
                    break
                if colour[child] == 1:
                    cycle = [node]
                    while cycle[-1] != child:
                        cycle.append(parent[cycle[-1]])
                    return cycle
            else:
                colour[node] = 2
                stack.pop()
    return None


def _acyclic_subsets(clique: tuple[int, ...], one_way: set[tuple[int, int]], k_min: int) -> set[frozenset[int]]:
    """Return the maximal subsets of `clique` of size >= `k_min` whose one-way arcs are acyclic.

    The search branches on the nodes of one cycle at a time, since an acyclic subset leaves out at least one node
    of every cycle.
    """
    found: set[frozenset[int]] = set()
    seen: set[frozenset[int]] = set()
    todo = [frozenset(clique)]
    while todo:
        members = todo.pop()
        if members in seen or len(members) < k_min:
            continue
        seen.add(members)
        cycle = _find_cycle(tuple(sorted(members)), one_way)
        if cycle is None:
            found.add(members)
            continue
        todo.extend(members - {node} for node in cycle)
    return {subset for subset in found if not any(subset < other for other in found)}


def directed_cliques(graph: nx.Graph | nx.DiGraph, k_min: int = MIN_K) -> tuple[list[frozenset[int]], list[Any]]:
    """Return the directed cliques of size >= `k_min` (as node indices) that percolation needs, and the node list.

    Each maximal clique of the skeleton contributes its maximal acyclic subsets. The result for the
    smallest `k_min` asked of a graph is cached on the graph object, and a larger `k_min` filters it.

    Arguments:
        graph: The graph. A DiGraph is read with its directions, an undirected graph as all double links.
        k_min: The smallest clique size kept.

    Returns:
        The directed cliques as frozensets of indices into the returned node list, and that list.

    """
    cached = _CLIQUE_CACHE.get(graph)
    if cached is not None and cached[0] <= k_min:
        cliques, nodes = cached[1], cached[2]
        return [clique for clique in cliques if len(clique) >= k_min], nodes
    skeleton, nodes, one_way = _skeleton(graph)
    cliques: list[frozenset[int]] = []
    for clique in skeleton.maximal_cliques(min=k_min):
        cliques.extend(_acyclic_subsets(tuple(clique), one_way, k_min))
    _CLIQUE_CACHE[graph] = (k_min, cliques, nodes)
    return cliques, nodes


def percolate(cliques: list[frozenset[int]], k: int) -> list[set[int]]:
    """Return the modules at `k`: unions of the cliques of size >= k that share a (k - 1)-subset.

    Arguments:
        cliques: Directed cliques, as returned by :func:`directed_cliques`.
        k: The clique size, at least :data:`MIN_K`.

    Returns:
        One set of node indices per module.

    """
    if k < MIN_K:
        msg = f'k must be at least {MIN_K}, got {k}'
        raise ValueError(msg)
    large = [clique for clique in cliques if len(clique) >= k]
    parent = list(range(len(large)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[int, ...], int] = {}
    for i, clique in enumerate(large):
        for key in itertools.combinations(sorted(clique), k - 1):
            j = owner.setdefault(key, i)
            if j != i:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b
    modules: dict[int, set[int]] = defaultdict(set)
    for i, clique in enumerate(large):
        modules[find(i)].update(clique)
    return list(modules.values())


def cpmd(graph: nx.Graph | nx.DiGraph, k: int) -> dict[int, list[Any]]:
    """Return the CPMd modules of `graph` at clique size `k`, as community ID -> member nodes.

    A module is the union of the directed k-cliques reachable from one another through cliques that share k - 1
    nodes, and a directed k-clique is a k-clique whose one-way arcs are acyclic (Palla et al. 2007). The result is
    deterministic, and modules are numbered by their smallest member's position in the graph's node order.

    Arguments:
        graph: The graph. A DiGraph is read with its directions, an undirected graph as all double links.
        k: The clique size, at least :data:`MIN_K`.

    Returns:
        Community ID -> member nodes. Nodes in no directed k-clique are absent.

    """
    if k < MIN_K:
        msg = f'k must be at least {MIN_K}, got {k}'
        raise ValueError(msg)
    cliques, nodes = directed_cliques(graph, MIN_K)
    modules = sorted(percolate(cliques, k), key=min)
    return {i: [nodes[v] for v in sorted(module)] for i, module in enumerate(modules)}


def largest_clique(graph: nx.Graph | nx.DiGraph) -> int:
    """Return the size of the largest directed clique, the largest k at which a module can exist (0 if none)."""
    cliques, _ = directed_cliques(graph, MIN_K)
    return max((len(clique) for clique in cliques), default=0)


# the ratio above which a module is considered giant (Palla et al. 2005)
GIANT_RATIO = 2.0


def no_giant_k(graph: nx.Graph | nx.DiGraph) -> int | None:
    """Return k by Palla et al.'s rule for unweighted graphs, CPM's documented default setting.

    The rule takes the smallest k at which no module is giant (Palla et al. 2005), a module being giant when it has
    more than :data:`GIANT_RATIO` times the nodes of the second largest. Where no k qualifies, the k at which the
    largest module is smallest relative to the second is taken, a k with one module counting as infinitely giant
    and ties going to the smaller k.

    Returns:
        The k, or None if the graph has no directed clique of :data:`MIN_K` nodes.

    """
    cliques, _ = directed_cliques(graph, MIN_K)
    top = max((len(clique) for clique in cliques), default=0)
    ratios: list[tuple[float, int]] = []
    for k in range(MIN_K, top + 1):
        sizes = sorted((len(module) for module in percolate(cliques, k)), reverse=True)
        ratio = sizes[0] / sizes[1] if len(sizes) > 1 else float('inf')
        if ratio <= GIANT_RATIO:
            return k
        ratios.append((ratio, k))
    return min(ratios)[1] if ratios else None


def cpmd_no_giant(graph: nx.Graph | nx.DiGraph) -> dict[int, list[Any]]:
    """Return the CPMd modules at the k :func:`no_giant_k` selects, or no modules if the graph has no clique."""
    k = no_giant_k(graph)
    return {} if k is None else cpmd(graph, k)
