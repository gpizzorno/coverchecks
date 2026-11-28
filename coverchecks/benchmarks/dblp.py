"""DBLP co-authorship subsamples with overlapping venue communities."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

# SNAP's full community file
COMMUNITY_FILE = 'com-dblp.all.cmty.txt'
EDGE_FILE = 'com-dblp.ungraph.txt'

# the default size band of the communities considered
# and the snowball's default settings
DEFAULT_MIN_COMMUNITY_SIZE = 20
DEFAULT_MAX_COMMUNITY_SIZE = 500
DEFAULT_MIN_SHARED = 3
DEFAULT_MAX_COMMUNITIES = 60

# acceptance screen discards subsamples failing any of these
# community floor is a fraction of `max_communities`
MIN_ACCEPTED_NODES = 200
MIN_ACCEPTED_COMMUNITY_FRACTION = 0.5
MIN_ACCEPTED_COMMUNITIES_FLOOR = 3
MIN_ACCEPTED_OVERLAP_PCT = 5.0


@dataclass
class DblpSubsample:
    """A DBLP subgraph with its overlapping reference cover of venues."""

    graph: nx.DiGraph
    ground_truth: dict[int, list[int]]
    seed_community: int
    params: dict[str, Any] = field(default_factory=dict)

    def stats(self) -> dict[str, Any]:
        """Summarize size, overlap, and reciprocity."""
        memberships: Counter[int] = Counter()
        for members in self.ground_truth.values():
            memberships.update(members)
        labelled = len(memberships)
        overlapping = sum(1 for c in memberships.values() if c > 1)
        sizes = [len(m) for m in self.ground_truth.values()]
        edges = set(self.graph.edges())
        reciprocal = sum(1 for u, v in edges if (v, u) in edges)
        return {
            'seed_community': self.seed_community,
            'n_nodes': self.graph.number_of_nodes(),
            'n_edges': self.graph.number_of_edges(),
            'n_communities': len(self.ground_truth),
            'labelled_nodes': labelled,
            'overlapping_nodes': overlapping,
            'overlap_pct': round(100 * overlapping / labelled, 2) if labelled else 0.0,
            'mean_memberships': round(sum(memberships.values()) / labelled, 3) if labelled else 0.0,
            'max_memberships': max(memberships.values()) if memberships else 0,
            'min_community_size': min(sizes) if sizes else 0,
            'max_community_size': max(sizes) if sizes else 0,
            # must be 100.0 (the undirected graph is loaded as reciprocal pairs)
            'reciprocity_pct': round(100 * reciprocal / len(edges), 2) if edges else 0.0,
        }

    def accepted(self) -> tuple[bool, str]:
        """Return whether the subsample passes the screen."""
        s = self.stats()
        requested = int(self.params.get('max_communities', DEFAULT_MAX_COMMUNITIES))
        floor = max(MIN_ACCEPTED_COMMUNITIES_FLOOR, int(MIN_ACCEPTED_COMMUNITY_FRACTION * requested))
        if s['n_nodes'] < MIN_ACCEPTED_NODES:
            return False, f'only {s["n_nodes"]} nodes'
        if s['n_communities'] < floor:
            return False, f'only {s["n_communities"]} communities (wanted >= {floor} of {requested})'
        # a collapsed reference (`collapse_to_partition`) has no overlap
        # so the floor does not apply
        if self.params.get('reference') != PARTITION_REFERENCE and s['overlap_pct'] < MIN_ACCEPTED_OVERLAP_PCT:
            return False, f'overlap {s["overlap_pct"]}% below {MIN_ACCEPTED_OVERLAP_PCT}%'
        return True, 'accepted'

    def save(self, path: str | Path) -> Path:
        """Write the subsample to a gzipped JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'seed_community': self.seed_community,
            'params': self.params,
            # edges stored as undirected pairs
            'edges': sorted({(min(u, v), max(u, v)) for u, v in self.graph.edges()}),
            'ground_truth': {str(k): sorted(v) for k, v in self.ground_truth.items()},
            'stats': self.stats(),
        }
        with gzip.open(path, 'wt', encoding='utf-8') as handle:
            json.dump(payload, handle)
        return path


# `params['reference']` of a subsample whose reference
# was collapsed by `collapse_to_partition`
PARTITION_REFERENCE = 'partition:edge-majority'


def collapse_to_partition(sample: DblpSubsample) -> DblpSubsample:
    """Return the same subsample with its venue reference collapsed to one membership per node.

    Each node is kept in the one community, amongst those it belongs to, that holds the most of its
    edges within the subsample, with ties going to the larger community and then to the lower id.
    Communities left with fewer than two members are dropped, as :func:`build_subsample` drops them.

    Arguments:
        sample: a subsample with its overlapping venue reference.

    Returns:
        A new subsample with the same graph, the collapsed reference, and `params['reference']` set
        to :data:`PARTITION_REFERENCE`.

    """
    memberships: dict[int, list[int]] = {}
    for community, members in sample.ground_truth.items():
        for node in members:
            memberships.setdefault(node, []).append(community)
    member_sets = {c: set(m) for c, m in sample.ground_truth.items()}
    chosen: dict[int, list[int]] = {}
    for node, communities in memberships.items():
        neighbours = set(sample.graph.successors(node)) | set(sample.graph.predecessors(node))
        best = max(sorted(communities), key=lambda c: (len(neighbours & member_sets[c]), len(member_sets[c]), -c))
        chosen.setdefault(best, []).append(node)
    truth = {c: sorted(nodes) for c, nodes in sorted(chosen.items()) if len(nodes) >= 2}  # noqa: PLR2004
    return DblpSubsample(
        graph=sample.graph,
        ground_truth=truth,
        seed_community=sample.seed_community,
        params={**sample.params, 'reference': PARTITION_REFERENCE},
    )


def load_subsample(path: str | Path) -> DblpSubsample:
    """Read a subsample written by :meth:`DblpSubsample.save`."""
    with gzip.open(Path(path), 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    graph = nx.DiGraph()
    for u, v in payload['edges']:
        graph.add_edge(int(u), int(v))
        graph.add_edge(int(v), int(u))
    return DblpSubsample(
        graph=graph,
        ground_truth={int(k): [int(n) for n in v] for k, v in payload['ground_truth'].items()},
        seed_community=payload['seed_community'],
        params=payload.get('params', {}),
    )


def load_communities(
    data_dir: str | Path,
    min_size: int = DEFAULT_MIN_COMMUNITY_SIZE,
    max_size: int = DEFAULT_MAX_COMMUNITY_SIZE,
) -> list[set[int]]:
    """Read SNAP's community file."""
    path = Path(data_dir) / 'DBLP' / COMMUNITY_FILE
    if not path.exists():
        msg = f'{path} not found, download com-dblp from SNAP into data/DBLP/'
        raise FileNotFoundError(msg)
    out = []
    with path.open() as handle:
        for line in handle:
            members = {int(tok) for tok in line.split()}
            if min_size <= len(members) <= max_size:
                out.append(members)
    return out


def select_communities(
    pool: list[set[int]],
    seed_index: int,
    min_shared: int = DEFAULT_MIN_SHARED,
    max_communities: int = DEFAULT_MAX_COMMUNITIES,
) -> list[int]:
    """Snowball from `seed_index`, greedily adding communities that share >= `min_shared` members.

    Each step adds the community that shares the most members with those chosen so far, and the
    result is a list of indices into `pool`, seed first.
    """
    chosen = [seed_index]
    covered = set(pool[seed_index])
    while len(chosen) < max_communities:
        best, best_shared = None, min_shared - 1
        for i, members in enumerate(pool):
            if i in chosen:
                continue
            shared = len(members & covered)
            if shared > best_shared:
                best, best_shared = i, shared
        if best is None:
            break
        chosen.append(best)
        covered |= pool[best]
    return chosen


def build_subsample(
    data_dir: str | Path,
    seed_index: int,
    *,
    pool: list[set[int]] | None = None,
    min_shared: int = DEFAULT_MIN_SHARED,
    max_communities: int = DEFAULT_MAX_COMMUNITIES,
) -> DblpSubsample:
    """Build one subsample seeded on `pool[seed_index]`."""
    data_dir = Path(data_dir)
    if pool is None:
        pool = load_communities(data_dir)

    chosen = select_communities(pool, seed_index, min_shared, max_communities)
    nodes = set().union(*(pool[i] for i in chosen))

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    edge_path = data_dir / 'DBLP' / EDGE_FILE
    with edge_path.open() as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            u, v = (int(tok) for tok in line.split())
            if u in nodes and v in nodes and u != v:
                # both directions of each undirected edge
                graph.add_edge(u, v)
                graph.add_edge(v, u)

    # drop isolated nodes
    graph.remove_nodes_from([n for n in list(graph) if graph.degree(n) == 0])
    kept = set(graph)
    truth = {
        idx: sorted(pool[idx] & kept)
        for idx in chosen
        if len(pool[idx] & kept) >= 2  # noqa: PLR2004
    }

    return DblpSubsample(
        graph=graph,
        ground_truth=truth,
        seed_community=seed_index,
        params={'min_shared': min_shared, 'max_communities': max_communities},
    )


def build_subsamples(
    data_dir: str | Path,
    out_dir: str | Path,
    n: int = 5,
    random_seed: int = 42,
    **kwargs: Any,
) -> list[Path]:
    """Draw `n` accepted subsamples from independent seeds and write them to `out_dir`."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    pool = load_communities(data_dir)
    rng = random.Random(random_seed)
    order = list(range(len(pool)))
    rng.shuffle(order)

    written: list[Path] = []
    # node set -> the seed that first produced it
    drawn: dict[frozenset[Any], int] = {}
    for seed_index in order:
        if len(written) >= n:
            break
        sample = build_subsample(data_dir, seed_index, pool=pool, **kwargs)
        ok, why = sample.accepted()
        if not ok:
            print(f'  seed {seed_index}: rejected ({why})')
            continue
        nodes = frozenset(sample.graph.nodes())
        if nodes in drawn:
            print(f'  seed {seed_index}: rejected (the same subsample as seed {drawn[nodes]})')
            continue
        drawn[nodes] = seed_index
        # the name carries `max_communities`
        mc = sample.params.get('max_communities', DEFAULT_MAX_COMMUNITIES)
        path = sample.save(out_dir / f'dblp_k{mc}_seed{seed_index}.json.gz')
        stats = sample.stats()
        print(
            f'  k{mc} seed {seed_index}: {stats["n_nodes"]} nodes / {stats["n_edges"]} edges, '
            f'{stats["n_communities"]} communities, {stats["overlap_pct"]}% overlapping '
            f'-> {path.name}'
        )
        written.append(path)
    return written
