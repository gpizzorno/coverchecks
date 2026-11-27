"""LinkCommunities (Ahn, Bagrow & Lehmann 2010) in the directed form of `linkcomm` (Kalinka & Tomancak 2011)."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

# `linkcomm`'s default weight for a common neighbour linked in opposite orientations
DEFAULT_DIRWEIGHT = 0.5
# the cut at maximal partition density
# the default of Ahn et al.
DENSITY = 'density'
# a cut at a given dendrogram height
HEIGHT = 'height'
# a cut at the density cut's similarity threshold scaled by a factor
RELATIVE = 'relative'
# number of decimals to which heights are rounded before the partition density is evaluated
HEIGHT_DECIMALS = 5

# one dendrogram per graph object, direction mode, and weight
# reused by every cut of a sweep
_DENDROGRAM_CACHE: weakref.WeakKeyDictionary[nx.Graph, dict[tuple[bool, float], LinkDendrogram]] = (
    weakref.WeakKeyDictionary()
)


def clear_cache() -> None:
    """Forget every cached dendrogram, so that the next call is timed from cold."""
    _DENDROGRAM_CACHE.clear()


def reduce_arcs(graph: nx.Graph | nx.DiGraph) -> tuple[list[Any], np.ndarray, np.ndarray, int]:
    """Return the nodes, the links kept as source and target indices, and the number of reverse arcs dropped.

    Loops are dropped, and so is every arc whose node pair has already appeared in `graph.edges()`, as `linkcomm`'s
    `edge.duplicates` does, so the result depends on the edge order. Nodes keep the graph's order, isolated ones
    included.
    """
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    seen: set[tuple[int, int]] = set()
    source: list[int] = []
    target: list[int] = []
    dropped = 0
    for u, v in graph.edges():
        if u == v:
            continue
        a, b = index[u], index[v]
        pair = (a, b) if a < b else (b, a)
        if pair in seen:
            dropped += 1
            continue
        seen.add(pair)
        source.append(a)
        target.append(b)
    return nodes, np.array(source, dtype=np.int64), np.array(target, dtype=np.int64), dropped


def _edge_pairs(n_nodes: int, source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return every pair of links that share a node, as (first link, second link, outer node i, outer node j).

    Links share at most one node after :func:`reduce_arcs`, so each pair appears once.
    """
    small = np.int32 if max(n_nodes, len(source)) < 2**31 - 1 else np.int64  # half the memory where it fits
    ends = np.concatenate([source, target]).astype(small)
    links = np.concatenate([np.arange(len(source)), np.arange(len(source))]).astype(small)
    others = np.concatenate([target, source]).astype(small)
    order = np.argsort(ends, kind='stable')
    ends, links, others = ends[order], links[order], others[order]
    degree = np.bincount(ends, minlength=n_nodes)
    start = np.concatenate([[0], np.cumsum(degree)[:-1]])
    first: list[np.ndarray] = []
    second: list[np.ndarray] = []
    outer_i: list[np.ndarray] = []
    outer_j: list[np.ndarray] = []
    for d in np.unique(degree[degree >= 2]):  # noqa: PLR2004
        hubs = np.flatnonzero(degree == d)
        block = start[hubs][:, None] + np.arange(d)[None, :]
        a, b = np.triu_indices(d, 1)
        first.append(links[block[:, a]].ravel())
        second.append(links[block[:, b]].ravel())
        outer_i.append(others[block[:, a]].ravel())
        outer_j.append(others[block[:, b]].ravel())
    if not first:
        empty = np.empty(0, dtype=small)
        return empty, empty, empty, empty
    return tuple(np.concatenate(parts) for parts in (first, second, outer_i, outer_j))


def _pair_counts(
    left: sparse.csr_matrix, right: sparse.csr_matrix, outer_i: np.ndarray, outer_j: np.ndarray
) -> np.ndarray:
    """Return (left @ right.T)[i, j] for each pair, as float64, freeing the product before returning.

    The counts are small integers, exact in the float32 holding the matrices.
    """
    product = (left @ right.T).tocsr()
    values = np.asarray(product[outer_i, outer_j], dtype=np.float64).ravel()
    del product
    return values


def _dissimilarities(  # noqa: PLR0913
    n_nodes: int,
    source: np.ndarray,
    target: np.ndarray,
    outer_i: np.ndarray,
    outer_j: np.ndarray,
    *,
    directed: bool,
    dirweight: float,
) -> np.ndarray:
    """Return the package's dissimilarity for each pair of outer nodes.

    The nodes are compared by their inclusive neighbourhoods n+(i), a node with all its in- and out-neighbours.
    Undirected, the dissimilarity is the Soergel distance, one minus Ahn et al.'s Jaccard coefficient. Directed, it
    is one minus the Tanimoto coefficient of Kalinka & Tomancak (2011), in which a common neighbour weighs 1 if both
    nodes link to it the same way and `dirweight` otherwise.
    """
    ones = np.ones(len(source), dtype=np.float32)
    sends = sparse.coo_matrix((ones, (source, target)), shape=(n_nodes, n_nodes)).tocsr()  # 1 for each kept arc i -> c
    undirected = ((sends + sends.T) > 0).astype(np.float32)
    inclusive = (undirected + sparse.identity(n_nodes, dtype=np.float32, format='csr')).tocsr()
    del undirected
    size = np.asarray(inclusive.sum(axis=1), dtype=np.float64).ravel()  # |n+(i)|
    common = _pair_counts(inclusive, inclusive, outer_i, outer_j)
    size_i, size_j = size[outer_i], size[outer_j]
    if not directed:
        # Soergel distance
        return (size_i + size_j - 2 * common) / (size_i + size_j - common)
    rest = (inclusive - sends).tocsr()  # the rest of n+(i), i itself, and the nodes that send to i
    del inclusive
    same = _pair_counts(sends, sends, outer_i, outer_j)
    same += _pair_counts(rest, rest, outer_i, outer_j)
    # round to the package's C float
    weight = float(np.float32(dirweight))
    weight_sum = same + weight * weight * (common - same)  # the dot product, W
    norm_i = weight_sum + (size_i - common)
    norm_j = weight_sum + (size_j - common)
    return 1.0 - weight_sum / (norm_i + norm_j - weight_sum)


@dataclass(frozen=True)
class LinkDendrogram:
    """A single-linkage dendrogram of a graph's links.

    Attributes:
        nodes: The graph's nodes, the list the indices below refer to.
        source: Each link's source node index, in the order the links were kept.
        target: Each link's target node index.
        heights: The height of each merge, nondecreasing. Merges at height 1 between links that share no
            node are implicit.
        left: One link of each merge.
        right: The other link of each merge.
        dropped_reciprocal: Reverse arcs removed by :func:`reduce_arcs`.

    """

    nodes: list[Any]
    source: np.ndarray
    target: np.ndarray
    heights: np.ndarray
    left: np.ndarray
    right: np.ndarray
    dropped_reciprocal: int

    @property
    def n_links(self) -> int:
        """Return the number of links clustered."""
        return len(self.source)

    def clusters_at(self, height: float, *, rounded: bool = False) -> list[np.ndarray]:
        """Return the clusters of two or more links merged at or below `height`, as arrays of link indices.

        `rounded` compares heights rounded to :data:`HEIGHT_DECIMALS` decimals, as the package does
        when it cuts at the maximal partition density. At height 1 or above every link is in one cluster.
        """
        if self.n_links == 0:
            return []
        if height >= 1.0:
            return [np.arange(self.n_links)] if self.n_links >= 2 else []  # noqa: PLR2004
        heights = np.round(self.heights, HEIGHT_DECIMALS) if rounded else self.heights
        upto = int(np.searchsorted(heights, height, side='right'))
        parent = np.arange(self.n_links)

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in zip(self.left[:upto].tolist(), self.right[:upto].tolist(), strict=True):
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_a] = root_b
        roots = np.array([find(i) for i in range(self.n_links)])
        order = np.argsort(roots, kind='stable')
        split = np.flatnonzero(np.diff(roots[order])) + 1
        return [group for group in np.split(order, split) if len(group) >= 2]  # noqa: PLR2004

    def density_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the rounded heights at which the partition density is evaluated, and D at each.

        D = (2 / M) * sum over clusters of m (m - n + 1) / ((n - 2)(n - 1)), with m a cluster's links and n
        its nodes, and a cluster of two nodes contributing zero (Ahn et al., Eq. 1). Links still apart after the
        spanning tree merge at height 1, as the package's do.
        """
        n_links = self.n_links
        if n_links == 0:
            return np.empty(0), np.empty(0)
        rounded = np.round(self.heights, HEIGHT_DECIMALS)
        parent = list(range(n_links))
        links = [1] * n_links
        members: list[set[int] | None] = [
            {int(s), int(t)} for s, t in zip(self.source.tolist(), self.target.tolist(), strict=True)
        ]
        total = 0.0
        components = n_links
        out_heights: list[float] = []
        out_density: list[float] = []

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for position, (a, b) in enumerate(zip(self.left.tolist(), self.right.tolist(), strict=True)):
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                set_a, set_b = members[root_a], members[root_b]
                assert set_a is not None  # only merged-away roots are None
                assert set_b is not None
                if len(set_a) < len(set_b):
                    root_a, root_b, set_a, set_b = root_b, root_a, set_b, set_a
                total -= _term(links[root_a], len(set_a)) + _term(links[root_b], len(set_b))
                set_a |= set_b
                members[root_b] = None
                parent[root_b] = root_a
                links[root_a] += links[root_b]
                total += _term(links[root_a], len(set_a))
                components -= 1
            last_in_group = position + 1 == len(rounded) or rounded[position + 1] != rounded[position]
            if last_in_group:
                out_heights.append(float(rounded[position]))
                out_density.append(2.0 / n_links * total)
        if components > 1:  # the links still apart merge at height 1
            used = len(set(self.source.tolist()) | set(self.target.tolist()))
            if out_heights and out_heights[-1] == 1.0:
                out_heights.pop()
                out_density.pop()
            out_heights.append(1.0)
            out_density.append(2.0 / n_links * _term(n_links, used))
        return np.array(out_heights), np.array(out_density)

    def density_cut(self) -> float | None:
        """Return the rounded height of the first maximum of the partition density, or None if D never exceeds 0."""
        heights, density = self.density_curve()
        best, height = 0.0, None
        for h, d in zip(heights.tolist(), density.tolist(), strict=True):
            if d > best:
                best, height = d, h
        return height


def _term(links: int, nodes: int) -> float:
    """Return a cluster's term of the partition density sum, zero for a cluster of two nodes."""
    if nodes <= 2:  # noqa: PLR2004
        return 0.0
    return links * (links - nodes + 1) / ((nodes - 2) * (nodes - 1))


def link_dendrogram(
    graph: nx.Graph | nx.DiGraph,
    *,
    dirweight: float = DEFAULT_DIRWEIGHT,
    directed: bool | None = None,
) -> LinkDendrogram:
    """Return the single-linkage dendrogram of `graph`'s links, cached on the graph object.

    Arguments:
        graph: The graph.
        dirweight: The weight of a common neighbour linked in opposite orientations, in (0, 1].
        directed: Whether to read directions, by default whether the graph is a DiGraph.

    Returns:
        The dendrogram.

    """
    directed = graph.is_directed() if directed is None else directed
    if directed and not 0.0 < dirweight <= 1.0:
        msg = f'dirweight must be in (0, 1], got {dirweight}'
        raise ValueError(msg)
    key = (directed, float(dirweight))
    cached = _DENDROGRAM_CACHE.get(graph)
    if cached is not None and key in cached:
        return cached[key]
    nodes, source, target, dropped = reduce_arcs(graph)
    first, second, outer_i, outer_j = _edge_pairs(len(nodes), source, target)
    if len(first):
        distance = _dissimilarities(
            len(nodes), source, target, outer_i, outer_j, directed=directed, dirweight=dirweight
        )
        n_links = len(source)
        low = np.minimum(first, second).astype(np.int64)
        high = np.maximum(first, second).astype(np.int64)
        del first, second, outer_i, outer_j
        # the spanning tree runs on dissimilarity + 1, so a zero stays in the sparse matrix
        # the merge heights are read back unshifted (the shift is not exact in floating point)
        tree = csgraph.minimum_spanning_tree(
            sparse.coo_matrix((distance + 1.0, (low, high)), shape=(n_links, n_links)).tocsr(),
        ).tocoo()
        pair_keys = low * n_links + high
        sorter = np.argsort(pair_keys)
        tree_low, tree_high = np.minimum(tree.row, tree.col), np.maximum(tree.row, tree.col)
        found = sorter[np.searchsorted(pair_keys, tree_low * n_links + tree_high, sorter=sorter)]
        heights = distance[found]
        order = np.lexsort((tree_high, tree_low, heights))
        heights, left, right = heights[order], tree_low[order], tree_high[order]
    else:
        heights = np.empty(0)
        left = right = np.empty(0, dtype=np.int64)
    dendrogram = LinkDendrogram(nodes, source, target, heights, left.astype(np.int64), right.astype(np.int64), dropped)
    _DENDROGRAM_CACHE.setdefault(graph, {})[key] = dendrogram
    return dendrogram


def link_communities(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    *,
    cut: str = DENSITY,
    height: float | None = None,
    factor: float | None = None,
    dirweight: float = DEFAULT_DIRWEIGHT,
    removetrivial: bool = True,
    directed: bool | None = None,
) -> dict[int, list[Any]]:
    """Return `graph`'s link communities as community ID -> member nodes.

    The result is deterministic, and communities are numbered by their first link's position.

    Arguments:
        graph: The graph. A DiGraph is read with its directions unless `directed` is False.
        cut: :data:`DENSITY` for the maximal partition density, :data:`HEIGHT` for `height`, or
            :data:`RELATIVE` for the density cut's similarity scaled by `factor`.
        height: The dendrogram height to cut at, required with :data:`HEIGHT`.
        factor: The multiple of the density cut's similarity threshold to cut at, required with
            :data:`RELATIVE`. The height 1 - factor * (1 - density cut) is compared after rounding, as the
            density cut is, so that factor 1 is exactly the density cut.
        dirweight: The weight of a common neighbour linked in opposite orientations.
        removetrivial: Drop clusters of exactly two links, as the package's main function does.
        directed: Whether to read directions, by default whether the graph is a DiGraph.

    Returns:
        Community ID -> member nodes, each node joining the community of every link it has. A node with no
        link in a community is absent.

    Raises:
        ValueError: on an unknown cut, a height cut without a height, or a relative cut without a positive factor.

    """
    dendrogram = link_dendrogram(graph, dirweight=dirweight, directed=directed)
    if cut == DENSITY:
        at = dendrogram.density_cut()
        clusters = [] if at is None else dendrogram.clusters_at(at, rounded=True)
    elif cut == HEIGHT:
        if height is None:
            msg = 'a height cut needs a height'
            raise ValueError(msg)
        clusters = dendrogram.clusters_at(height)
    elif cut == RELATIVE:
        if factor is None or factor <= 0:
            msg = f'a relative cut needs a positive factor, got {factor}'
            raise ValueError(msg)
        at = dendrogram.density_cut()
        target = None if at is None else round(1.0 - factor * (1.0 - at), HEIGHT_DECIMALS)
        clusters = [] if target is None else dendrogram.clusters_at(target, rounded=True)
    else:
        msg = f'cut must be {DENSITY!r}, {HEIGHT!r} or {RELATIVE!r}, got {cut!r}'
        raise ValueError(msg)
    if removetrivial:
        clusters = [cluster for cluster in clusters if len(cluster) != 2]  # noqa: PLR2004
    clusters.sort(key=lambda cluster: int(cluster.min()))
    nodes = dendrogram.nodes
    cover: dict[int, list[Any]] = {}
    for i, cluster in enumerate(clusters):
        members = np.unique(np.concatenate([dendrogram.source[cluster], dendrogram.target[cluster]]))
        cover[i] = [nodes[v] for v in members.tolist()]
    return cover
