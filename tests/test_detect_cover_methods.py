"""Tests for the gridless methods, ego-splitting and CD-DAWN, on the real-data path.

Both run through `detect_cover` and `run_arm` as OSLOM and SLPA do, at the defaults that the comparison's default
protocol scores as `gt_omega_default`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.diagnostics import DEFAULT_ARMS, REALDATA_DEFAULTS, detect_cover, parse_arms, run_arm

_SPEC = importlib.util.spec_from_file_location(
    'compare_methods', Path(__file__).parent.parent / 'scripts' / 'compare_methods.py')
assert _SPEC is not None
assert _SPEC.loader is not None
comparison = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(comparison)

# `detect_cover`'s names mapped to the comparison's method labels
_LABELS = {'ego_splitting': 'ego-splitting', 'cd_dawn': 'CD-DAWN'}


def _graph() -> nx.DiGraph:
    """Build two directed 5-cliques joined by one arc each way."""
    graph = nx.DiGraph()
    for clique in (['l0', 'l1', 'l2', 'l3', 'l4'], ['r0', 'r1', 'r2', 'r3', 'r4']):
        graph.add_edges_from((u, v, {'weight': 2.0}) for u in clique for v in clique if u != v)
    graph.add_edge('l0', 'r0', weight=1.0)
    graph.add_edge('r1', 'l1', weight=1.0)
    return graph


@pytest.mark.parametrize('method', ['ego_splitting', 'cd_dawn'])
def test_the_gridless_methods_run_through_detect_cover(method: str) -> None:
    graph = _graph()
    for weighted in (False, True):
        cover = detect_cover(graph, method, None, 1, weighted=weighted)
        assert cover
        assert isinstance(cover, dict)
        members = {node for community in cover.values() for node in community}
        assert members <= set(graph.nodes())


def test_method_settings_overlay_the_defaults() -> None:
    base = detect_cover(_graph(), 'ego_splitting', None, 1, weighted=False)
    coarse = detect_cover(_graph(), 'ego_splitting', None, 1, weighted=False,
                          method_settings={'min_community_size': 1})
    assert base  # both run, so the overlay reaches the method without error
    assert coarse


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match='unknown method'):
        detect_cover(_graph(), 'leiden', None, 1, weighted=False)


def test_the_defaults_are_the_comparisons_default_protocol_cell() -> None:
    """A real-data stability row and `gt_omega_default` read the same settings."""
    for method, label in _LABELS.items():
        ours = {key: float(value) if isinstance(value, (int, float)) else value
                for key, value in REALDATA_DEFAULTS[method].items()}
        theirs = {key: float(value) if isinstance(value, (int, float)) else value
                  for key, value in comparison.DEFAULT_SETTINGS[label].items()}
        assert ours == theirs, (method, ours, theirs)


def test_run_arm_records_the_setting_it_ran() -> None:
    row = run_arm(_graph(), 'dev', 'ego_splitting', None, weighted=False, seeds=(1, 2),
                  method_settings=REALDATA_DEFAULTS['ego_splitting'])
    assert row['method'] == 'ego_splitting'
    assert row['threshold'] is None
    assert row['method_settings'] == REALDATA_DEFAULTS['ego_splitting']
    assert 'omega_mean' in row or 'omega_estimate_gib' in row
    bare = run_arm(_graph(), 'dev', 'ego_splitting', None, weighted=False, seeds=(1, 2))
    assert 'method_settings' not in bare, 'recorded only when given, so rows without settings keep their shape'


def test_a_submission_line_without_arms_still_means_the_original_four() -> None:
    assert [method for _, method in parse_arms(None)] == ['oslom', 'slpa'] * 2
    assert all(arm.split(':')[1] in ('oslom', 'slpa') for arm in DEFAULT_ARMS)
    assert parse_arms(['weighted:cd_dawn']) == [(True, 'cd_dawn')]
    assert parse_arms(['unweighted:ego_splitting']) == [(False, 'ego_splitting')]
