"""Tests of the wiki-topcats subsampler.

Most tests run on a synthetic fixture, and the few that need the real 481 MB dataset skip without it.
"""

from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from coverchecks.benchmarks import (
    build_subsamples,
    induce_subgraphs,
    load_categories,
    load_subsample,
    select_categories,
)
from coverchecks.benchmarks.wikitopcats import CATEGORIES_FILE, EDGES_FILE

REAL_DATA = Path('data/wiki-topcats')
needs_real_data = pytest.mark.skipif(
    not (REAL_DATA / CATEGORIES_FILE).exists(),
    reason='wiki-topcats not present. See data/README.md',
)


@pytest.fixture
def fake_wikitopcats(tmp_path: Path) -> Path:
    """Build a miniature wiki-topcats, with overlapping categories over chains of arcs.

    Categories A to D chain together by shared nodes, 'isolated' shares nothing, and 'tiny' and 'huge' sit outside the
    size band.
    """
    categories = {
        'Category:A': range(30),
        'Category:B': range(20, 50),  # shares ten with A
        'Category:C': range(40, 70),  # shares ten with B
        'Category:D': range(60, 90),  # shares ten with C
        'Category:isolated': range(200, 230),
        'Category:tiny': range(300, 303),
        'Category:huge': range(500),
    }
    lines = [f'{name}; {" ".join(str(n) for n in members)}\n' for name, members in categories.items()]
    (tmp_path / CATEGORIES_FILE).write_text(''.join(lines))

    edges = []
    for base in (0, 20, 40, 60, 200):
        for i in range(base, base + 29):
            edges.append((i, i + 1))
            if i % 3 == 0:
                edges.append((i + 1, i))  # some reciprocity, not all
    (tmp_path / EDGES_FILE).write_text(''.join(f'{u} {v}\n' for u, v in edges))
    return tmp_path


# ---------------------------------------------------------------------------
# category loading
# ---------------------------------------------------------------------------


def test_size_band_filters_both_extremes(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    assert 'Category:tiny' not in categories, 'below the band'
    assert 'Category:huge' not in categories, 'above the band'
    assert 'Category:A' in categories


def test_size_band_is_a_difficulty_knob(fake_wikitopcats: Path) -> None:
    wide = load_categories(fake_wikitopcats, min_size=1, max_size=1000)
    narrow = load_categories(fake_wikitopcats, min_size=25, max_size=35)
    assert len(narrow) < len(wide)


def test_missing_data_gives_an_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r'data/README\.md'):
        load_categories(tmp_path)


# ---------------------------------------------------------------------------
# snowball selection
# ---------------------------------------------------------------------------


def test_snowball_follows_shared_nodes(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    chosen = select_categories(categories, 'Category:A', min_shared=10, max_categories=10)

    assert chosen[0] == 'Category:A', 'seed must come first'
    assert 'Category:B' in chosen, 'B shares 10 nodes with A'
    assert 'Category:isolated' not in chosen, 'shares nothing with the pool'


def test_min_shared_tightens_the_selection(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    loose = select_categories(categories, 'Category:A', min_shared=1, max_categories=10)
    tight = select_categories(categories, 'Category:A', min_shared=11, max_categories=10)

    assert len(tight) < len(loose)
    assert tight == ['Category:A'], 'nothing shares more than 10 nodes'


def test_max_categories_caps_growth(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    assert len(select_categories(categories, 'Category:A', min_shared=10, max_categories=2)) == 2


def test_target_nodes_stops_growth(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    chosen = select_categories(categories, 'Category:A', min_shared=10, max_categories=10, target_nodes=35)
    assert len(chosen) < 4


def test_exclude_keeps_selections_disjoint(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    chosen = select_categories(
        categories,
        'Category:A',
        min_shared=10,
        max_categories=10,
        exclude={'Category:B'},
    )
    assert 'Category:B' not in chosen


def test_unknown_seed_raises(fake_wikitopcats: Path) -> None:
    categories = load_categories(fake_wikitopcats, min_size=10, max_size=100)
    with pytest.raises(KeyError, match='not in the filtered catalogue'):
        select_categories(categories, 'Category:nonexistent')


# ---------------------------------------------------------------------------
# subgraph induction
# ---------------------------------------------------------------------------


def test_induce_subgraphs_handles_all_pools_in_one_pass(fake_wikitopcats: Path) -> None:
    pools = [set(range(30)), set(range(200, 230))]
    graphs = induce_subgraphs(fake_wikitopcats, pools)

    assert len(graphs) == 2
    for graph, pool in zip(graphs, pools, strict=True):
        assert graph.is_directed()
        assert set(graph.nodes()) <= pool, 'induced graph escaped its pool'


def test_induced_subgraph_keeps_only_internal_edges(fake_wikitopcats: Path) -> None:
    pool = set(range(10))
    graph = induce_subgraphs(fake_wikitopcats, [pool])[0]
    assert all(u in pool and v in pool for u, v in graph.edges())


# ---------------------------------------------------------------------------
# end-to-end construction
# ---------------------------------------------------------------------------


def test_build_subsamples_produces_usable_ground_truth(fake_wikitopcats: Path) -> None:
    subsamples = build_subsamples(
        fake_wikitopcats,
        n_subsamples=1,
        min_category_size=10,
        max_category_size=100,
        min_shared=10,
        max_categories=4,
        min_categories=2,
        min_nodes=20,
    )

    assert len(subsamples) == 1
    sub = subsamples[0]
    assert sub.graph.is_directed()
    assert sub.ground_truth
    # the reference cover holds only nodes present in the induced subgraph
    present = set(sub.graph.nodes())
    for members in sub.ground_truth.values():
        assert set(members) <= present


def test_build_subsamples_rejects_isolated_seeds(fake_wikitopcats: Path) -> None:
    """A seed whose snowball cannot grow is screened out, not returned as a subsample."""
    subsamples = build_subsamples(
        fake_wikitopcats,
        n_subsamples=5,
        min_category_size=10,
        max_category_size=100,
        min_shared=10,
        max_categories=4,
        min_categories=3,
        min_nodes=50,
    )
    assert all(len(s.ground_truth) >= 3 for s in subsamples)
    assert all(s.seed_category != 'Category:isolated' for s in subsamples)


def test_build_subsamples_raises_when_nothing_qualifies(fake_wikitopcats: Path) -> None:
    with pytest.raises(ValueError, match='No seed produced'):
        build_subsamples(
            fake_wikitopcats,
            n_subsamples=1,
            min_category_size=10,
            max_category_size=100,
            min_shared=10,
            min_categories=99,
            min_nodes=10_000,
        )


def test_build_subsamples_is_reproducible(fake_wikitopcats: Path) -> None:
    kwargs: dict[str, Any] = {
        'min_category_size': 10,
        'max_category_size': 100,
        'min_shared': 10,
        'max_categories': 4,
        'min_categories': 2,
        'min_nodes': 20,
        'random_seed': 7,
    }
    first = build_subsamples(fake_wikitopcats, n_subsamples=1, **kwargs)[0]
    second = build_subsamples(fake_wikitopcats, n_subsamples=1, **kwargs)[0]
    assert first.seed_category == second.seed_category
    assert first.ground_truth == second.ground_truth


def test_subsample_round_trips_through_disk(fake_wikitopcats: Path, tmp_path: Path) -> None:
    original = build_subsamples(
        fake_wikitopcats,
        n_subsamples=1,
        min_category_size=10,
        max_category_size=100,
        min_shared=10,
        max_categories=4,
        min_categories=2,
        min_nodes=20,
    )[0]
    path = original.save(tmp_path / 'sub.json.gz')
    restored = load_subsample(path)

    assert nx.utils.graphs_equal(original.graph, restored.graph)
    assert restored.ground_truth == original.ground_truth
    assert restored.seed_category == original.seed_category
    assert restored.params == original.params


def test_stats_reports_overlap_and_directedness(fake_wikitopcats: Path) -> None:
    sub = build_subsamples(
        fake_wikitopcats,
        n_subsamples=1,
        min_category_size=10,
        max_category_size=100,
        min_shared=10,
        max_categories=4,
        min_categories=2,
        min_nodes=20,
    )[0]
    stats = sub.stats()

    assert stats['n_nodes'] > 0
    assert stats['mean_memberships'] >= 1.0
    assert 0 <= stats['overlap_pct'] <= 100
    assert 0 <= stats['reciprocity_pct'] <= 100


# ---------------------------------------------------------------------------
# against the real dataset
# ---------------------------------------------------------------------------


@pytest.mark.network
@needs_real_data
def test_real_categories_match_published_counts() -> None:
    """The full category count detects a corrupted or truncated download."""
    everything = load_categories(REAL_DATA, min_size=0, max_size=10**9)
    assert len(everything) == 17364

    band = load_categories(REAL_DATA)
    assert 10_000 < len(band) < 17_364, 'default band should keep most but not all categories'


@pytest.mark.network
@needs_real_data
def test_real_subsample_is_directed_and_overlapping() -> None:
    sub = build_subsamples(REAL_DATA, n_subsamples=1, target_nodes=3000, random_seed=42)[0]
    stats = sub.stats()

    assert stats['n_nodes'] > 500
    assert stats['n_communities'] >= 20
    assert stats['overlap_pct'] > 5, 'ground truth should genuinely overlap'
    # a mostly reciprocal graph would be undirected in effect, defeating DQ, LQ, and DLPA
    assert stats['reciprocity_pct'] < 80
