"""Tests for link communities in `linkcomm`'s directed form (`coverchecks/methods/link_communities.py`).

The first reference, always run, is a literal rendering of the package's C++ in plain Python, with set neighbourhoods,
the directed weights pair by pair, a naive single linkage, and the partition density recomputed after each group of
merges. The second is the package itself, through `Rscript`, skipped unless R can load it from the tools folder's
`rlib/` (`bash scripts/build_linkcomm_rlib.sh` builds it).
"""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from coverchecks.methods.link_communities import (
    DENSITY,
    HEIGHT,
    HEIGHT_DECIMALS,
    RELATIVE,
    link_communities,
    link_dendrogram,
    reduce_arcs,
)
from coverchecks.methods.wecan import DEFAULT_RLIB

CUTS = (0.3, 0.5, 0.7, 0.8, 0.9)


def _random_digraph(seed: int) -> nx.DiGraph:
    rnd = random.Random(seed)
    n, p, reciprocity = rnd.choice([(14, 0.3, 0.3), (20, 0.2, 0.2), (25, 0.15, 0.4), (30, 0.12, 0.25)])
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n))
    pairs = list(itertools.combinations(range(n), 2))
    rnd.shuffle(pairs)
    for a, b in pairs:
        if rnd.random() < p:
            u, v = (a, b) if rnd.random() < 0.5 else (b, a)
            graph.add_edge(u, v)
            if rnd.random() < reciprocity:
                graph.add_edge(v, u)
    return graph


def _cover(clusters: Iterable[Iterable]) -> list[list]:
    return sorted(sorted(members) for members in clusters)


def _package_arcs(graph: nx.DiGraph) -> list[tuple]:
    """Return the arcs the package keeps: no loops, and only the first arc of each node pair."""
    seen: set[frozenset] = set()
    arcs: list[tuple] = []
    for u, v in graph.edges():
        if u != v and frozenset((u, v)) not in seen:
            seen.add(frozenset((u, v)))
            arcs.append((u, v))
    return arcs


def _package_dissimilarity(arcs: list[tuple], *, directed: bool, dirweight: float) -> Callable[[object, object], float]:
    """Return the package's dissimilarity between two outer nodes, as its C++ computes it pair by pair."""
    arc_set = set(arcs)
    neighbours: dict = defaultdict(set)
    for u, v in arcs:
        neighbours[u].add(v)
        neighbours[v].add(u)
    opposite = float(np.float32(dirweight))

    def dissimilarity(i: object, j: object) -> float:
        a, b = neighbours[i] | {i}, neighbours[j] | {j}
        common = a & b
        if not directed:
            return (len(a) + len(b) - 2 * len(common)) / (len(a) + len(b) - len(common))
        weight = {c: 1.0 if ((i, c) in arc_set) == ((j, c) in arc_set) else opposite for c in common}
        dot = norm_a = norm_b = 0.0
        for node in sorted(a | b):
            x = weight[node] if node in common else float(node in a)
            y = weight[node] if node in common else float(node in b)
            dot, norm_a, norm_b = dot + x * y, norm_a + x * x, norm_b + y * y
        return 1.0 - dot / (norm_a + norm_b - dot)

    return dissimilarity


def _reference(graph: nx.DiGraph, *, directed: bool, dirweight: float = 0.5) -> tuple[list[tuple], list[tuple]]:
    """Return the package's arcs, and its single-linkage merges as (height, links of the merged cluster)."""
    arcs = _package_arcs(graph)
    dissimilarity = _package_dissimilarity(arcs, directed=directed, dirweight=dirweight)
    distance: dict[tuple[int, int], float] = {}
    for e, f in itertools.combinations(range(len(arcs)), 2):
        shared = set(arcs[e]) & set(arcs[f])
        if len(shared) == 1:
            (i,) = set(arcs[e]) - shared
            (j,) = set(arcs[f]) - shared
            distance[(e, f)] = dissimilarity(i, j)
    clusters = [frozenset([e]) for e in range(len(arcs))]
    merges: list[tuple] = []
    while len(clusters) > 1:  # naive single linkage, with links that share no node at distance 1
        gap, x, y = min((min(distance.get((min(e, f), max(e, f)), 1.0) for e in clusters[x] for f in clusters[y]), x, y)
                        for x, y in itertools.combinations(range(len(clusters)), 2))
        merged = clusters[x] | clusters[y]
        clusters = [c for k, c in enumerate(clusters) if k not in (x, y)] + [merged]
        merges.append((gap, merged))
    return arcs, merges


def _state(merges: list[tuple], upto: int) -> list[frozenset]:
    """Return the clusters of two or more links after the first `upto` merges."""
    clusters: list[frozenset] = []
    for _, merged in merges[:upto]:
        clusters = [c for c in clusters if not c <= merged] + [merged]
    return clusters


def _reference_cover(graph: nx.DiGraph, *, directed: bool, height: float | None = None,
                     removetrivial: bool = True) -> list[list]:
    arcs, merges = _reference(graph, directed=directed)
    n_links = len(arcs)

    def nodes(cluster: frozenset) -> set:
        return {node for e in cluster for node in arcs[e]}

    if height is None:  # the partition density cut, evaluated at the end of each group of rounded heights
        rounded = [round(gap, HEIGHT_DECIMALS) for gap, _ in merges]
        best, upto = 0.0, None
        for k in range(len(merges)):
            if k + 1 < len(merges) and rounded[k + 1] == rounded[k]:
                continue
            density = 0.0
            for cluster in _state(merges, k + 1):
                m, n = len(cluster), len(nodes(cluster))
                density += 0.0 if n <= 2 else m * (m - n + 1) / ((n - 2) * (n - 1))
            density *= 2.0 / n_links
            if density > best:
                best, upto = density, k + 1
        clusters = [] if upto is None else _state(merges, upto)
    else:
        clusters = _state(merges, sum(1 for gap, _ in merges if gap <= height))
    if removetrivial:
        clusters = [c for c in clusters if len(c) != 2]
    return _cover([nodes(c) for c in clusters])


@pytest.mark.parametrize('seed', range(24))
def test_matches_the_package_rendered_in_python(seed: int) -> None:
    """The partition density cut and five height cuts equal the literal rendering, directed and not."""
    graph = _random_digraph(seed)
    directed = seed % 3 != 2
    assert _cover(link_communities(graph, directed=directed).values()) == _reference_cover(graph, directed=directed)
    for height in CUTS:
        ours = link_communities(graph, cut=HEIGHT, height=height, removetrivial=False, directed=directed)
        assert _cover(ours.values()) == _reference_cover(graph, directed=directed, height=height,
                                                         removetrivial=False)


def test_two_triangles_sharing_a_node_are_two_communities() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2), (0, 3), (3, 4), (0, 4)])
    assert _cover(link_communities(graph).values()) == [[0, 1, 2], [0, 3, 4]]


def test_the_first_arc_of_a_reciprocated_pair_is_kept() -> None:
    graph = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 2)])
    nodes, source, target, dropped = reduce_arcs(graph)
    assert dropped == 1
    assert [(nodes[s], nodes[t]) for s, t in zip(source, target, strict=True)] == [(0, 1), (1, 2)]


def test_every_link_has_merged_at_height_one() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (3, 4), (4, 5)])  # two components of links
    assert _cover(link_communities(graph, cut=HEIGHT, height=1.0, removetrivial=False).values()) == [[0, 1, 2, 3, 4, 5]]
    heights, _ = link_dendrogram(graph).density_curve()
    assert heights[-1] == 1.0


def test_removetrivial_drops_clusters_of_two_links() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (3, 4), (4, 5), (5, 3), (3, 6)])
    kept = link_communities(graph, cut=HEIGHT, height=0.9, removetrivial=False)
    dropped = link_communities(graph, cut=HEIGHT, height=0.9)
    assert [0, 1, 2] in kept.values()  # the path 0 -> 1 -> 2 is a cluster of two links
    assert [0, 1, 2] not in dropped.values()
    assert len(dropped) == len(kept) - 1


def test_a_cut_needs_a_known_rule_and_a_height_cut_a_height() -> None:
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    with pytest.raises(ValueError, match='height'):
        link_communities(graph, cut=HEIGHT)
    with pytest.raises(ValueError, match='cut must be'):
        link_communities(graph, cut='median')
    with pytest.raises(ValueError, match='dirweight'):
        link_dendrogram(graph, dirweight=1.5)


def test_deterministic_and_cached_per_graph() -> None:
    graph = _random_digraph(7)
    assert link_communities(graph) == link_communities(graph)
    assert link_dendrogram(graph) is link_dendrogram(graph)
    assert link_dendrogram(graph) is not link_dendrogram(graph, dirweight=0.25)


@pytest.mark.parametrize('seed', range(8))
def test_a_relative_cut_scales_the_density_cut_similarity(seed: int) -> None:
    """A factor of 1 is the density cut, and another factor the height cut at 1 - factor * (1 - density cut)."""
    graph = _random_digraph(seed)
    at = link_dendrogram(graph).density_cut()
    assert at is not None
    assert link_communities(graph, cut=RELATIVE, factor=1.0) == link_communities(graph, cut=DENSITY)
    for factor in (0.8, 1.25):
        target = round(1.0 - factor * (1.0 - at), HEIGHT_DECIMALS)
        expected = [c for c in link_dendrogram(graph).clusters_at(target, rounded=True) if len(c) != 2]
        assert len(link_communities(graph, cut=RELATIVE, factor=factor)) == len(expected)
    with pytest.raises(ValueError, match='positive factor'):
        link_communities(graph, cut=RELATIVE, factor=0.0)


def test_an_empty_graph_has_no_communities() -> None:
    assert link_communities(nx.DiGraph()) == {}
    assert link_communities(nx.DiGraph([(0, 1)])) == {}


# ---------------------------------------------------------------------------
# the package itself
# ---------------------------------------------------------------------------

_DRIVER = r"""
suppressMessages({ .libPaths(c(Sys.getenv('R_LIBS_USER'), .libPaths())); library(linkcomm) })
a <- commandArgs(trailingOnly = TRUE)
el <- utils::read.table(a[1], sep = '\t', colClasses = 'character')
setwd(tempdir())
x <- getLinkCommunities(el, hcmethod = 'single', edglim = 1e9, directed = a[3] == '1',
                        dirweight = 0.5, plot = FALSE, verbose = FALSE)
nodes_of <- function(obj) lapply(split(as.character(obj$nodeclusters$node), obj$nodeclusters$cluster), sort)
quote <- function(v) paste0('[', paste0('"', v, '"', collapse = ','), ']')
covers <- function(L) paste0('[', paste(vapply(L, quote, ''), collapse = ','), ']')
cuts <- lapply(as.numeric(strsplit(a[4], ',')[[1]]), function(h) {
  y <- tryCatch(suppressMessages(newLinkCommsAt(x, cutat = h)), error = function(e) NULL)
  if (is.null(y)) list() else unname(nodes_of(y))
})
writeLines(sprintf('{"pdmax": %.17g, "n_edges": %d, "clusters": %s, "cuts": [%s]}', x$pdmax, nrow(x$edgelist),
                   covers(unname(nodes_of(x))), paste(vapply(cuts, covers, ''), collapse = ',')), a[2])
"""


def _r_has_linkcomm() -> bool:
    env = {**os.environ, 'R_LIBS_USER': os.environ.get('R_LIBS_USER') or str(DEFAULT_RLIB)}
    try:
        probe = subprocess.run(['Rscript', '--vanilla', '-e', 'suppressMessages(library(linkcomm, lib.loc = '
                                'c(Sys.getenv("R_LIBS_USER"), .libPaths())))'],
                               capture_output=True, env=env, timeout=60, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


needs_linkcomm = pytest.mark.skipif(not _r_has_linkcomm(), reason='R cannot load linkcomm (scripts/build_linkcomm_rlib.sh)')


def run_package(graph: nx.DiGraph, workdir: Path, *, directed: bool = True) -> dict:
    """Run `linkcomm` on `graph`'s edges in their order, in memory and with single linkage."""
    edges = workdir / 'edges.tsv'
    edges.write_text(''.join(f'{u}\t{v}\n' for u, v in graph.edges()))
    driver = workdir / 'driver.R'
    driver.write_text(_DRIVER)
    out = workdir / 'out.json'
    env = {**os.environ, 'R_LIBS_USER': os.environ.get('R_LIBS_USER') or str(DEFAULT_RLIB)}
    subprocess.run(['Rscript', '--vanilla', str(driver), str(edges), str(out), '1' if directed else '0',
                    ','.join(map(str, CUTS))], check=True, capture_output=True, env=env, timeout=3600)
    return json.loads(out.read_text())


def as_text(cover: list | dict) -> list[list[str]]:
    clusters = cover.values() if isinstance(cover, dict) else cover
    return sorted(sorted(str(node) for node in members) for members in clusters)


@needs_linkcomm
@pytest.mark.parametrize('seed', range(12))
def test_matches_the_package(seed: int, tmp_path: Path) -> None:
    """The links kept, the density cut's height, and the covers at it and at five height cuts match `linkcomm`'s."""
    graph = _random_digraph(seed)
    directed = seed % 3 != 2
    reference = run_package(graph, tmp_path, directed=directed)
    dendrogram = link_dendrogram(graph, directed=directed)
    assert dendrogram.n_links == reference['n_edges']
    assert dendrogram.density_cut() == pytest.approx(reference['pdmax'], abs=10 ** -HEIGHT_DECIMALS / 2)
    assert as_text(link_communities(graph, cut=DENSITY, directed=directed)) == as_text(reference['clusters'])
    for height, expected in zip(CUTS, reference['cuts'], strict=True):
        ours = link_communities(graph, cut=HEIGHT, height=height, removetrivial=False, directed=directed)
        assert as_text(ours) == as_text(expected)
