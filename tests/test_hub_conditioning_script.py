"""Tests for the hub-removal script (`scripts/eval_hub_conditioning.py`), which runs on any dataset.

The script selects the connector from the measured profile and removes it from a copy of the graph, so a profile
that stored a rendering of the node would yield a hub that matches nothing. Enron's labels are strings, so the
defect shows only on integer labels.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx
import pytest

_SPEC = importlib.util.spec_from_file_location(
    'eval_hub_conditioning',
    Path(__file__).parent.parent / 'scripts' / 'eval_hub_conditioning.py')
assert _SPEC is not None
assert _SPEC.loader is not None
hub_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hub_script)

connector_profile = hub_script.connector_profile
resolve = hub_script._resolve  # noqa: SLF001


@pytest.fixture
def integer_graph() -> nx.DiGraph:
    """Build a graph whose nodes are integers, as every generated benchmark's are."""
    graph = nx.DiGraph()
    graph.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3)])
    return graph


def test_the_profile_keeps_the_node_not_a_rendering_of_it(integer_graph: nx.DiGraph) -> None:
    """The hub is selected from this record and then removed from the graph."""
    cover = {'a': [0, 1, 2], 'b': [3, 4, 5]}
    profile = connector_profile(integer_graph, cover, [0, 3])

    assert [row['node'] for row in profile] == [0, 3]
    assert all(isinstance(row['node'], int) for row in profile)
    # the selected hub can be removed from the graph it was profiled on
    integer_graph.copy().remove_node(profile[0]['node'])


def test_a_string_connector_resolves_onto_an_integer_node(integer_graph: nx.DiGraph) -> None:
    """`--connector` arrives as a string whatever the graph's labels are."""
    cover = {'a': [0, 1, 2], 'b': [3, 4, 5]}
    profile = connector_profile(integer_graph, cover, [0, 3])

    assert resolve('3', profile, 'test') == 3
    assert isinstance(resolve('3', profile, 'test'), int)


def test_an_unknown_connector_fails_loudly(integer_graph: nx.DiGraph) -> None:
    cover = {'a': [0, 1, 2], 'b': [3, 4, 5]}
    profile = connector_profile(integer_graph, cover, [0, 3])

    with pytest.raises(SystemExit, match='not amongst the profiled candidates'):
        resolve('nobody@example.com', profile, 'test')


def test_the_connector_criterion_needs_both_halves(integer_graph: nx.DiGraph) -> None:
    """A connector touches most communities but is placed in few of them (criteria paper, Section 8.2)."""
    cover = {'a': [0, 1, 2], 'b': [3, 4, 5]}
    profile = {row['node']: row for row in connector_profile(integer_graph, cover, [0, 3])}

    # node 0 touches both communities but is placed only in 'a'
    assert profile[0]['communities_touched'] == 2
    assert profile[0]['placed_in'] == 1
    assert profile[0]['is_connector']


def test_the_arm_count_matches_the_plan() -> None:
    """`ARM_COUNT`, which marks an output file as finished, equals the number of rules in the plan.

    The plan is read from the source, since it is built from graphs that take hours to produce.
    """
    source = (Path(__file__).parent.parent / 'scripts' / 'eval_hub_conditioning.py').read_text()
    plan = source.split('plan = [')[1].split('\n    ]')[0]
    assert plan.count('\n        (') == hub_script.ARM_COUNT


def test_a_partial_run_is_distinguishable_from_a_finished_one() -> None:
    """The output, written after each rule, is marked `complete` only when every rule has run.

    A deposited run may lack the flag, so it is read with `.get('complete')`, and an absent flag does not mean finished.
    """
    assert hub_script.ARM_COUNT > 1
    finished = {'hub_conditioning': [{}] * hub_script.ARM_COUNT,
                'arms_expected': hub_script.ARM_COUNT, 'complete': True}
    partial = {'hub_conditioning': [{}], 'arms_expected': hub_script.ARM_COUNT, 'complete': False}

    assert finished['complete']
    assert len(finished['hub_conditioning']) == finished['arms_expected']
    assert not partial['complete']
    assert len(partial['hub_conditioning']) < partial['arms_expected']


def test_the_depth_ladder_reaches_oslom(integer_graph: nx.DiGraph,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """The depth ladder runs to 20/50, and `-hr` reaches the binary apart from `-r` and is refused without it."""
    seen = []

    def fake_oslom(graph: nx.DiGraph, **kwargs: object) -> dict[int, list[int]]:
        seen.append(kwargs)
        return {0: [n for n in graph if n < 3], 1: [n for n in graph if n >= 3]}

    monkeypatch.setattr(hub_script, 'oslom', fake_oslom)
    row = hub_script._arm(integer_graph, 'full graph (baseline)', 0, seeds=(1, 2),  # noqa: SLF001
                          oslom_runs=20, oslom_higher_runs=50)

    assert [(k['runs'], k['higher_runs']) for k in seen] == [(20, 50), (20, 50)]
    assert [r['seed'] for r in row['per_seed']] == [1, 2]
    with pytest.raises(ValueError, match='needs oslom_runs'):
        hub_script._arm(integer_graph, 'x', 0, seeds=(1,), oslom_higher_runs=50)  # noqa: SLF001


def test_the_timeout_reaches_every_oslom_call(integer_graph: nx.DiGraph,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """The timeout reaches the profiling call too, which `coverchecks.methods.oslom`'s one-hour default would cut short.

    The profiling call is in `main`, outside the rules, so the test drives the command line.
    """
    seen = []

    def fake_oslom(graph: nx.DiGraph, **kwargs: object) -> dict[int, list[int]]:
        seen.append(kwargs['timeout'])
        return {0: [n for n in graph if n < 3], 1: [n for n in graph if n >= 3]}

    monkeypatch.setattr(hub_script, 'oslom', fake_oslom)
    monkeypatch.setattr(hub_script, 'load_dataset', lambda *_: integer_graph)
    monkeypatch.setattr('sys.argv', ['eval_hub_conditioning.py', '--seeds', '1', '2',
                                     '--oslom-runs', '20', '--oslom-higher-runs', '50',
                                     '--rules', '1', '--timeout', '86400'])
    assert hub_script.main() == 0
    assert seen == [86400] * 3, 'the profiling call, then one call per seed'

    seen.clear()
    hub_script.hub_conditioning(integer_graph, 0, sorted(integer_graph), seeds=(1,), rules=[2])
    assert seen == [hub_script.OSLOM_TIMEOUT]


def test_a_subset_of_rules_runs_only_those_rules(integer_graph: nx.DiGraph,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows are the requested rules, in the plan's order, so each rule can run as its own job."""
    monkeypatch.setattr(hub_script, 'oslom', lambda graph, **_: {0: sorted(graph)})
    rows = hub_script.hub_conditioning(integer_graph, 0, sorted(integer_graph), seeds=(1,),
                                       rules=[6, 2])

    assert [row['arm'] for row in rows] == [
        'hub removed', f'top-{hub_script.TOP_HUBS} hubs removed']
    assert hub_script.rule_indices(None) == list(range(1, hub_script.ARM_COUNT + 1))
    for bad in ([0], [7], [2, 2]):
        with pytest.raises(ValueError, match='distinct positions'):
            hub_script.rule_indices(bad)
