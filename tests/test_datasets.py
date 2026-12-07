"""Tests for the dataset loader (`coverchecks/datasets.py`), which names a real graph as it names a benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from coverchecks.datasets import load_dataset

DATA = Path('data')


def test_the_error_for_an_unknown_dataset_names_the_patterns_it_accepts() -> None:
    with pytest.raises(KeyError, match='edgelist:<path>'):
        load_dataset('not_a_dataset', DATA)


# ---------------------------------------------------------------------------
# Enron
# ---------------------------------------------------------------------------


def _write_enron_edges(root: Path) -> Path:
    """Build a minimal `enron-edges.csv` in the shape `scripts/build_enron.py` emits."""
    path = root / 'enron' / 'enron-edges.csv'
    path.parent.mkdir(parents=True)
    path.write_text(
        'source,target,timestamp,message_id\n'
        'a@enron.com,b@enron.com,100,<m1>\n'
        'a@enron.com,b@enron.com,200,<m2>\n'   # same pair again -> weight 2
        'a@enron.com,c@external.com,300,<m3>\n'
        'b@enron.com,b@enron.com,400,<m4>\n',  # self-loop, must be dropped
    )
    return path


def test_enron_edges_are_aggregated_into_weights(tmp_path: Path) -> None:
    """The file has one row per delivered message, and the loader counts them into an edge weight."""
    _write_enron_edges(tmp_path)

    graph = load_dataset('enron', data_dir=tmp_path)

    assert graph['a@enron.com']['b@enron.com']['weight'] == 2
    assert graph['a@enron.com']['c@external.com']['weight'] == 1


def test_enron_self_loops_are_dropped(tmp_path: Path) -> None:
    _write_enron_edges(tmp_path)

    graph = load_dataset('enron', data_dir=tmp_path)

    assert not graph.has_edge('b@enron.com', 'b@enron.com')


def test_enron_can_be_restricted_to_internal_addresses(tmp_path: Path) -> None:
    _write_enron_edges(tmp_path)

    graph = load_dataset('enron', data_dir=tmp_path, options={'internal_only': True})

    assert 'c@external.com' not in graph


def test_enron_min_weight_prunes_one_off_pairs(tmp_path: Path) -> None:
    _write_enron_edges(tmp_path)

    graph = load_dataset('enron', data_dir=tmp_path, options={'min_weight': 2})

    assert graph.has_edge('a@enron.com', 'b@enron.com')
    assert not graph.has_edge('a@enron.com', 'c@external.com')


def test_a_missing_enron_build_names_the_script(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r'build_enron\.py'):
        load_dataset('enron', data_dir=tmp_path)


# ---------------------------------------------------------------------------
# SNAP email-Enron
# ---------------------------------------------------------------------------


def test_snap_email_enron_is_loaded_reciprocated(tmp_path) -> None:
    import gzip  # noqa: PLC0415

    from coverchecks.datasets import EMAIL_ENRON_SNAP, load_dataset  # noqa: PLC0415

    path = tmp_path / EMAIL_ENRON_SNAP
    path.parent.mkdir(parents=True)
    with gzip.open(path, 'wt') as handle:
        handle.write('# Undirected graph\n# FromNodeId\tToNodeId\n0\t1\n1\t0\n1\t2\n3\t3\n')
    graph = load_dataset('email-enron-snap', tmp_path)

    assert set(graph.edges()) == {(0, 1), (1, 0), (1, 2), (2, 1)}, 'reciprocated, self-loop dropped'


def test_a_missing_snap_email_enron_says_how_to_fetch_it(tmp_path) -> None:
    import pytest  # noqa: PLC0415

    from coverchecks.datasets import load_dataset  # noqa: PLC0415

    with pytest.raises(FileNotFoundError, match='curl -L -o'):
        load_dataset('email-enron-snap', tmp_path)


def test_a_missing_email_eu_core_says_how_to_download_it(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r'curl -L https://snap\.stanford\.edu/data/\$f\.txt\.gz'):
        load_dataset('email-eu-core', tmp_path)


def test_a_missing_wikitopcats_subsample_gives_the_command_that_builds_the_papers_subsamples(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match='--n 5 --extend 20'):
        load_dataset('wikitopcats:sub00', tmp_path)


def test_a_missing_advogato_export_is_fetched_from_its_archived_copy(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r'curl -sL --compressed .*web\.archive\.org/web/20260227133427id_/'):
        load_dataset('advogato', tmp_path)


def test_an_advogato_export_other_than_the_papers_is_refused(tmp_path: Path) -> None:
    """Netzschleuder replaced the export, so a fresh download is a different graph, which the loader refuses."""
    folder = tmp_path / 'advogato'
    folder.mkdir()
    (folder / 'edges.csv').write_text('# source, target, level, weight\n0,1,Journeyer,0.8\n')
    with pytest.raises(ValueError, match='not the export read by the papers'):
        load_dataset('advogato', tmp_path)


def test_a_large_suite_loads_from_its_own_directory(tmp_path) -> None:
    """`lfr-large:` reads `data/lfr-large`, which git ignores, and never `data/lfr-benchmarks`."""
    from coverchecks.benchmarks import LFR_LARGE_DIR, generate_lfr  # noqa: PLC0415
    from coverchecks.datasets import load_dataset, load_ground_truth  # noqa: PLC0415

    benchmark = generate_lfr(n_nodes=300, mu=0.3, min_community=20, max_community=60, seed=2)
    benchmark.save(tmp_path / LFR_LARGE_DIR / 'lfr10k_toy.json.gz')

    graph = load_dataset('lfr-large:lfr10k_toy', tmp_path)
    assert sorted(graph.edges()) == sorted(benchmark.graph.edges())
    assert load_ground_truth('lfr-large:lfr10k_toy', tmp_path) == benchmark.ground_truth
    with pytest.raises(FileNotFoundError):
        load_dataset('lfr:lfr10k_toy', tmp_path)


def test_the_undirected_projection_merges_arcs_and_keeps_every_node() -> None:
    """`projection: undirected` presents a directed graph as an `nx.Graph` (`project`)."""
    import networkx as nx  # noqa: PLC0415

    from coverchecks.datasets import project  # noqa: PLC0415

    directed = nx.DiGraph([(1, 2), (2, 1), (2, 3)])
    directed.add_node(7)
    undirected = project(directed, {'projection': 'undirected'})
    assert not undirected.is_directed()
    assert sorted(undirected.nodes()) == [1, 2, 3, 7]
    assert sorted(tuple(sorted(e)) for e in undirected.edges()) == [(1, 2), (2, 3)]
    assert project(directed, {}) is directed, 'no projection named, the graph as loaded'


def test_the_projection_refuses_what_it_does_not_define() -> None:
    import networkx as nx  # noqa: PLC0415

    from coverchecks.datasets import project  # noqa: PLC0415

    with pytest.raises(ValueError, match='unknown projection'):
        project(nx.DiGraph([(1, 2)]), {'projection': 'reciprocal'})
    with pytest.raises(ValueError, match='unweighted'):
        project(nx.DiGraph([(1, 2, {'weight': 2.0})]), {'projection': 'undirected'})


def test_a_planted_graph_loads_projected_through_the_options() -> None:
    directed = load_dataset('lfr:lfr_mu30_on300_om2', DATA)
    undirected = load_dataset('lfr:lfr_mu30_on300_om2', DATA, {'projection': 'undirected'})
    assert directed.is_directed()
    assert not undirected.is_directed()
    assert set(undirected.nodes()) == set(directed.nodes())
    reciprocated = sum(1 for u, v in directed.edges() if directed.has_edge(v, u)) // 2
    assert undirected.number_of_edges() == directed.number_of_edges() - reciprocated
