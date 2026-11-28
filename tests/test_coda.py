"""Tests for CoDA through the authors' library and this project's driver (`coverchecks/methods/coda.py`).

The oracle is the authors' driver, `examples/coda/coda.cpp`, built from the same objects (`coda_stock`). At one
thread and the stock seed it gives the out- and in-communities of `coda_coverchecks`
(`vendor/coda/coda_coverchecks.cpp`), which differs from it only in its options and output format. Tests that run a
binary are skipped until `scripts/build_coda.sh` has been run.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.cluster.methods import run_parameter_set
from coverchecks.datasets import load_dataset
from coverchecks.methods.coda import (
    DEFAULT_BINARY,
    MIN_COMMUNITY_SIZE,
    STOCK_BINARY,
    CodaCover,
    CodaNotBuiltError,
    coda,
    intersection_cover,
    read_output,
    relative_k,
    write_edgelist,
)

built = pytest.mark.skipif(not DEFAULT_BINARY.exists(), reason='bash scripts/build_coda.sh has not been run')
DATASET = 'lfr:lfr_mu30_on300_om2'


@pytest.fixture(scope='module')
def planted() -> nx.Graph | nx.DiGraph:
    return load_dataset(DATASET, data_dir='data')


def test_the_edge_list_drops_self_loops_and_doubles_undirected_edges(tmp_path) -> None:
    directed = nx.DiGraph([('a', 'b'), ('b', 'b'), ('b', 'c')])
    nodes = write_edgelist(directed, tmp_path / 'd.tsv')
    assert nodes == ['a', 'b', 'c']
    assert (tmp_path / 'd.tsv').read_text().splitlines() == ['0\t1', '1\t2']
    undirected = nx.Graph([('a', 'b')])
    write_edgelist(undirected, tmp_path / 'u.tsv')
    assert sorted((tmp_path / 'u.tsv').read_text().splitlines()) == ['0\t1', '1\t0']


def test_the_output_pairs_each_communitys_out_and_in_members(tmp_path) -> None:
    path = tmp_path / 'cover.txt'
    path.write_text('#K\t2\nout\t0\t1\t2\nin\t1\t2\t3\nout\nin\t4\n')
    k, communities = read_output(path)
    assert k == 2
    assert communities == [({'0', '1', '2'}, {'1', '2', '3'}), (set(), {'4'})]
    path.write_text('#K\t1\nout\t0\n')
    with pytest.raises(ValueError, match='unpaired'):
        read_output(path)
    path.write_text('out\t0\nin\t0\n')
    with pytest.raises(ValueError, match='#K'):
        read_output(path)


def test_a_node_is_a_member_only_as_both_out_and_in_member() -> None:
    nodes = ['a', 'b', 'c', 'd', 'e']
    communities = [({'0', '1', '2', '3'}, {'1', '2', '3', '4'}), ({'0', '1', '2'}, {'0', '1'})]
    # the second community's intersection has two members, under the minimum of three
    assert MIN_COMMUNITY_SIZE == 3
    assert intersection_cover(communities, nodes) == {0: ['b', 'c', 'd']}


def test_a_relative_setting_rounds_the_node_count_over_its_divisor() -> None:
    assert relative_k(1_000, 200) == 5
    assert relative_k(50_000, 10) == 5_000
    assert relative_k(10, 200) == 1


def test_the_call_takes_a_fixed_k_or_a_selection_list_but_not_both(planted) -> None:
    with pytest.raises(ValueError, match='fixed k'):
        coda(planted, 5, seed=1, select=(5, 6))
    with pytest.raises(ValueError, match='fixed k'):
        coda(planted, None, seed=1)
    with pytest.raises(CodaNotBuiltError, match=r'build_coda\.sh'):
        coda(planted, 5, seed=1, binary=Path('/nonexistent/coda_coverchecks'))


@pytest.mark.coda
@built
def test_a_fixed_k_fit_repeats_exactly_at_one_seed_and_records_its_k(planted) -> None:
    first, again = coda(planted, 8, seed=42), coda(planted, 8, seed=42)
    assert isinstance(first, CodaCover)
    assert first.notes == {'coda_k': 8}
    assert first == again
    assert 0 < len(first) <= 8
    assert all(len(members) >= MIN_COMMUNITY_SIZE for members in first.values())
    assert set().union(*map(set, first.values())) <= set(planted.nodes())


@pytest.mark.coda
@built
@pytest.mark.skipif(not STOCK_BINARY.exists(), reason='the stock driver is built beside coda_coverchecks')
def test_the_driver_reproduces_the_stock_driver_at_one_thread(planted, tmp_path) -> None:
    """The drivers agree on every out- and in-community of three or more at one K, one thread, and the stock seed 10."""
    edges = tmp_path / 'edges.tsv'
    write_edgelist(planted, edges)
    k = 12
    subprocess.run([str(DEFAULT_BINARY), f'-i:{edges}', f'-o:{tmp_path / "ours.txt"}', f'-c:{k}', '-s:10', '-nt:1'],
                   capture_output=True, check=True)
    subprocess.run([str(STOCK_BINARY), f'-i:{edges}', f'-o:{tmp_path}/stock_', f'-c:{k}', '-nt:1'],
                   capture_output=True, check=True)
    _, ours = read_output(tmp_path / 'ours.txt')

    def stock(side: str) -> set[frozenset[str]]:
        # SNAP's DumpCmtyVV ends each line with a tab
        lines = (tmp_path / f'stock_cmtyvv.{side}.txt').read_text().splitlines()
        return {frozenset(name for name in line.split('\t') if name) for line in lines if line.strip()}

    for side, index in (('out', 0), ('in', 1)):
        assert {frozenset(c[index]) for c in ours if len(c[index]) >= MIN_COMMUNITY_SIZE} == stock(side)


@pytest.mark.coda
@built
def test_held_out_selection_chooses_from_its_list(planted) -> None:
    cover = coda(planted, None, seed=42, select=(5, 6, 8))
    assert cover.notes['coda_k'] in {5, 6, 8}


@pytest.mark.coda
@built
def test_the_harness_row_carries_the_k_each_seed_fitted(planted) -> None:
    """A relative setting resolves on the graph, and the row records the result as `coda_k_min`, `_max`, and `_mean`."""
    params = {'graph_label': 'x', 'combination_id': 'c0', 'k_arm': {'k_rule': 'relative', 'divisor': 200.0, 'k': 0}}
    row = run_parameter_set(planted, params, method='coda', n_seeds=2, stability_metrics=())
    assert row['n_seeds'] == 2
    assert row['coda_k_min'] == row['coda_k_max'] == row['coda_k_mean'] == relative_k(planted.number_of_nodes(), 200)
    assert len(row['communities_list']) == 2
