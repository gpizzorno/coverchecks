"""Build directed, overlapping-ground-truth benchmarks from the wiki-topcats network."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

CATEGORIES_FILE = 'wiki-topcats-categories.txt'
EDGES_FILE = 'wiki-topcats.txt'

# defaults that put a subsample near the size of `email-eu-core`
DEFAULT_MIN_CATEGORY_SIZE = 50
DEFAULT_MAX_CATEGORY_SIZE = 400
DEFAULT_MIN_SHARED = 10
DEFAULT_MAX_CATEGORIES = 60


@dataclass
class Subsample:
    """A directed subgraph of wiki-topcats with its overlapping reference cover of categories."""

    graph: nx.DiGraph
    ground_truth: dict[int, list[int]]
    category_names: dict[int, str]
    seed_category: str
    params: dict[str, Any] = field(default_factory=dict)

    def stats(self) -> dict[str, Any]:
        """Summarize the subsample: size, directedness, and the overlap of its reference cover."""
        memberships: Counter[int] = Counter()
        for members in self.ground_truth.values():
            memberships.update(members)

        labelled = len(memberships)
        overlapping = sum(1 for count in memberships.values() if count > 1)
        sizes = [len(m) for m in self.ground_truth.values()]

        edges = set(self.graph.edges())
        reciprocal = sum(1 for u, v in edges if (v, u) in edges)

        return {
            'seed_category': self.seed_category,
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
            'reciprocity_pct': round(100 * reciprocal / len(edges), 2) if edges else 0.0,
        }

    def save(self, path: str | Path) -> Path:
        """Write the subsample to a gzipped JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'seed_category': self.seed_category,
            'params': self.params,
            'edges': [[int(u), int(v)] for u, v in self.graph.edges()],
            'ground_truth': {str(k): [int(n) for n in v] for k, v in self.ground_truth.items()},
            'category_names': {str(k): v for k, v in self.category_names.items()},
            'stats': self.stats(),
        }
        with gzip.open(path, 'wt', encoding='utf-8') as handle:
            json.dump(payload, handle)
        return path


def load_subsample(path: str | Path) -> Subsample:
    """Read a subsample written by :meth:`Subsample.save`."""
    with gzip.open(Path(path), 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)

    graph = nx.DiGraph()
    graph.add_edges_from((u, v) for u, v in payload['edges'])

    return Subsample(
        graph=graph,
        ground_truth={int(k): v for k, v in payload['ground_truth'].items()},
        category_names={int(k): v for k, v in payload['category_names'].items()},
        seed_category=payload['seed_category'],
        params=payload.get('params', {}),
    )


def load_categories(
    data_dir: str | Path,
    min_size: int = DEFAULT_MIN_CATEGORY_SIZE,
    max_size: int = DEFAULT_MAX_CATEGORY_SIZE,
) -> dict[str, set[int]]:
    """Load categories within a size band.

    Arguments:
        data_dir: Directory containing ``wiki-topcats-categories.txt``
        min_size: Smallest category to keep
        max_size: Largest category to keep

    Returns:
        Mapping of category name -> member node IDs

    """
    path = Path(data_dir) / CATEGORIES_FILE
    if not path.exists():
        msg = f'{path} not found. data/README.md gives the download commands.'
        raise FileNotFoundError(msg)

    categories: dict[str, set[int]] = {}
    with path.open() as handle:
        for line in handle:
            name, _, rest = line.partition(';')
            members = {int(token) for token in rest.split()}
            if min_size <= len(members) <= max_size:
                categories[name.strip()] = members
    return categories


def select_categories(  # noqa: C901, PLR0913
    categories: dict[str, set[int]],
    seed_category: str,
    min_shared: int = DEFAULT_MIN_SHARED,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    target_nodes: int | None = None,
    exclude: set[str] | None = None,
) -> list[str]:
    """Snowball outward from a seed category to topically adjacent ones.

    Each step adds the category that shares the most nodes with the pool assembled so far.

    Arguments:
        categories: Candidate categories, as returned by :func:`load_categories`
        seed_category: Category to start from
        min_shared: Minimum nodes a candidate must share with the pool to be added
        max_categories: Stop once this many categories have been chosen
        target_nodes: Stop early once the pool reaches this many nodes
        exclude: Categories to leave out (used to keep subsamples disjoint)

    Returns:
        Chosen category names, seed first

    """
    if seed_category not in categories:
        msg = f'Seed category {seed_category!r} not in the filtered catalogue'
        raise KeyError(msg)

    node_to_categories: defaultdict[int, list[str]] = defaultdict(list)
    for name, members in categories.items():
        for node in members:
            node_to_categories[node].append(name)

    blocked = set(exclude or ())
    chosen = [seed_category]
    pool: set[int] = set()
    overlaps: Counter[str] = Counter()

    def absorb(name: str) -> None:
        """Add a category's members to the pool and refresh candidate overlap counts."""
        for node in categories[name] - pool:
            pool.add(node)
            for candidate in node_to_categories[node]:
                if candidate not in blocked and candidate not in chosen:
                    overlaps[candidate] += 1

    absorb(seed_category)

    while len(chosen) < max_categories:
        if target_nodes is not None and len(pool) >= target_nodes:
            break

        best: str | None = None
        best_overlap = min_shared - 1
        for candidate, overlap in overlaps.items():
            if candidate not in chosen and candidate not in blocked and overlap > best_overlap:
                best, best_overlap = candidate, overlap

        if best is None:
            break  # nothing left that shares enough nodes

        chosen.append(best)
        del overlaps[best]
        absorb(best)

    return chosen


def induce_subgraphs(data_dir: str | Path, pools: list[set[int]]) -> list[nx.DiGraph]:
    """Induce a directed subgraph for each node pool in a single pass over the edge list.

    Arguments:
        data_dir: Directory containing ``wiki-topcats.txt``
        pools: Node sets to induce on

    Returns:
        One DiGraph per pool, in the same order

    """
    path = Path(data_dir) / EDGES_FILE
    if not path.exists():
        msg = f'{path} not found. data/README.md gives the download commands.'
        raise FileNotFoundError(msg)

    graphs = [nx.DiGraph() for _ in pools]
    with path.open() as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            head, _, tail = line.partition(' ')
            source = int(head)
            target = int(tail)
            if source == target:
                continue
            for pool, graph in zip(pools, graphs, strict=True):
                if source in pool and target in pool:
                    graph.add_edge(source, target)
    return graphs


def build_subsamples(  # noqa: C901, PLR0913
    data_dir: str | Path,
    n_subsamples: int = 1,
    min_category_size: int = DEFAULT_MIN_CATEGORY_SIZE,
    max_category_size: int = DEFAULT_MAX_CATEGORY_SIZE,
    min_shared: int = DEFAULT_MIN_SHARED,
    max_categories: int = DEFAULT_MAX_CATEGORIES,
    target_nodes: int | None = None,
    min_categories: int = 20,
    min_nodes: int = 1000,
    disjoint: bool = True,  # noqa: FBT001
    random_seed: int = 42,
    max_attempts_per_subsample: int = 40,
) -> list[Subsample]:
    """Build independent benchmark subsamples from wiki-topcats.

    Seed categories are drawn at random, and a snowball with fewer than ``min_categories``
    categories or ``min_nodes`` nodes is rejected. A warning is printed when fewer than
    ``n_subsamples`` are built.

    Arguments:
        data_dir: Directory containing the wiki-topcats files
        n_subsamples: How many to build
        min_category_size: Smallest category to consider
        max_category_size: Largest category to consider
        min_shared: Minimum shared nodes for snowball expansion
        max_categories: Category budget per subsample
        target_nodes: Stop growing a subsample at this node count
        min_categories: Reject a subsample yielding fewer communities than this
        min_nodes: Reject a subsample smaller than this
        disjoint: Prevent subsamples from reusing categories
        random_seed: Seed for choosing seed categories
        max_attempts_per_subsample: Seeds to try per accepted subsample before giving up

    Returns:
        List of subsamples with the reference cover restricted to nodes present in each subgraph

    Raises:
        ValueError: If the size band is empty, or no seed meets the acceptance criteria

    """
    categories = load_categories(data_dir, min_category_size, max_category_size)
    if not categories:
        msg = f'No categories in size band [{min_category_size}, {max_category_size}]'
        raise ValueError(msg)

    rng = random.Random(random_seed)
    candidates = sorted(categories)
    rng.shuffle(candidates)

    used: set[str] = set()
    selections: list[list[str]] = []
    rejected = 0
    budget = n_subsamples * max_attempts_per_subsample

    for seed_category in candidates[:budget]:
        if len(selections) >= n_subsamples:
            break
        if seed_category in used:
            continue

        chosen = select_categories(
            categories,
            seed_category,
            min_shared=min_shared,
            max_categories=max_categories,
            target_nodes=target_nodes,
            exclude=used if disjoint else None,
        )
        pool_size = len(set().union(*(categories[name] for name in chosen)))

        if len(chosen) < min_categories or pool_size < min_nodes:
            rejected += 1
            continue

        selections.append(chosen)
        if disjoint:
            used.update(chosen)

    if not selections:
        msg = (
            f'No seed produced a subsample with >= {min_categories} categories and '
            f'>= {min_nodes} nodes. Lower min_shared, widen the size band, or relax the '
            f'acceptance thresholds.'
        )
        raise ValueError(msg)

    if len(selections) < n_subsamples:
        print(
            f'warning: built {len(selections)} of {n_subsamples} requested subsamples '
            f'({rejected} seeds rejected as too small or isolated)',
        )

    pools = [set().union(*(categories[name] for name in chosen)) for chosen in selections]
    graphs = induce_subgraphs(data_dir, pools)

    params = {
        'min_categories': min_categories,
        'min_nodes': min_nodes,
        'min_category_size': min_category_size,
        'max_category_size': max_category_size,
        'min_shared': min_shared,
        'max_categories': max_categories,
        'target_nodes': target_nodes,
        'disjoint': disjoint,
        'random_seed': random_seed,
    }

    subsamples = []
    for chosen, graph in zip(selections, graphs, strict=True):
        active = set(graph.nodes())
        ground_truth: dict[int, list[int]] = {}
        names: dict[int, str] = {}
        for index, name in enumerate(chosen):
            members = sorted(categories[name] & active)
            if members:  # a category can vanish entirely once isolated nodes are dropped
                ground_truth[index] = members
                names[index] = name
        subsamples.append(
            Subsample(
                graph=graph,
                ground_truth=ground_truth,
                category_names=names,
                seed_category=chosen[0],
                params=dict(params),
            ),
        )

    return subsamples
