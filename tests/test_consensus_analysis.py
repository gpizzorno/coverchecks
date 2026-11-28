"""Tests for the consensus curve reader (`scripts/analyse_consensus.py`).

A cover disjoint from the `nodes=` universe of `omega_index` or `overlapping_nmi` places every pair apart in both
covers, which scores as perfect agreement. A stability of exactly 1.000 can therefore come from a hardcoded node set,
or from `json.dump` turning integer node keys into strings.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks.metrics.omega_index import omega_index

_SPEC = importlib.util.spec_from_file_location(
    'analyse_consensus', Path(__file__).parent.parent / 'scripts' / 'analyse_consensus.py')
assert _SPEC is not None
assert _SPEC.loader is not None
analyse_consensus = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyse_consensus)

# the script's internals, bound once, since the script is loaded by path and is not an importable package
DisjointNodeSetError = analyse_consensus.DisjointNodeSetError
covers_for = analyse_consensus._covers_for  # noqa: SLF001
require_shared_nodes = analyse_consensus._require_shared_nodes  # noqa: SLF001
restorer = analyse_consensus._restorer  # noqa: SLF001


def _write_stream(run_dir: Path, cover: dict, combination_id: str = 'abc123') -> None:
    """Write the two files `_covers_for` reads: a results table and one stored cover."""
    (run_dir / 'covers').mkdir(parents=True)
    (run_dir / 'covers' / f'{combination_id}.json').write_text(json.dumps([cover]))
    (run_dir / 'results.csv').write_text(
        f'combination_id,tau,n_runs\n{combination_id},0.5,8\n')


def test_integer_node_keys_are_restored(tmp_path: Path) -> None:
    """A cover saved over an integer-keyed graph reloads onto that graph's own nodes.

    Unrestored, the keys come back as '0', '1', and '2', which match no node in the graph.
    """
    _write_stream(tmp_path, {'0': [0], '1': [0], '2': [1]})
    restore = restorer([0, 1, 2])
    covers = covers_for(tmp_path, restore)
    members = sorted(m for community in covers['abc123'].values() for m in community)
    assert members == [0, 1, 2]
    assert all(isinstance(m, int) for m in members)


def test_unknown_keys_are_left_alone(tmp_path: Path) -> None:
    _write_stream(tmp_path, {'Letter 1-1-1': [0], 'Spring Grove': [0]})
    restore = restorer(['Letter 1-1-1', 'Spring Grove'])
    covers = covers_for(tmp_path, restore)
    members = sorted(m for community in covers['abc123'].values() for m in community)
    assert members == ['Letter 1-1-1', 'Spring Grove']


def test_disjoint_covers_raise_rather_than_scoring_one() -> None:
    grouped = {(0.5, 8): [{'c0': ['a', 'b']}, {'c0': ['a', 'b']}]}
    with pytest.raises(DisjointNodeSetError, match='share no nodes'):
        require_shared_nodes(grouped, [0, 1, 2], 'advogato')


def test_overlapping_node_sets_are_accepted() -> None:
    grouped = {(0.5, 8): [{'c0': [0, 1]}, {'c0': [0, 2]}]}
    require_shared_nodes(grouped, [0, 1, 2], 'advogato')


def test_disjoint_covers_would_otherwise_score_a_perfect_one() -> None:
    """Two covers that disagree on their own nodes would score one over a node set neither touches.

    Every pair then shares zero communities in both covers, the chance correction becomes 0/0, and the convention
    resolves it to one (criteria paper, Section 3.3).
    """
    one, two = {'c0': ['a', 'b', 'c'], 'c1': ['d']}, {'c0': ['a'], 'c1': ['b', 'c', 'd']}
    assert omega_index(one, two, nodes=['a', 'b', 'c', 'd']) < 0.5
    # over a node set neither cover touches, the universe is refused
    with pytest.raises(ValueError, match='not in the node universe'):
        omega_index(one, two, nodes=[0, 1, 2])
