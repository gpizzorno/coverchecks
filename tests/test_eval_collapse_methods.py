"""Tests for `scripts/eval_collapse_methods.py`: any method's covers collapsed, from several run roots.

The fixture is an original and a continued sweep of one planted graph, in two run roots. One setting's covers are the
planted cover itself, so its detected Omega is one, every node planted in two communities is assigned two, and the
recall of the added memberships is full.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from coverchecks.datasets import load_ground_truth

DATASET = 'lfr:lfr_mu30_on300_om2'
STEM = 'lfr_mu30_on300_om2'
needs_data = pytest.mark.skipif(not Path('data/lfr-benchmarks/lfr_mu30_on300_om2.json.gz').exists(),
                                reason='LFR benchmarks not built -- run scripts/build_lfr.py')

_SPEC = importlib.util.spec_from_file_location(
    'eval_collapse_methods', Path(__file__).parent.parent / 'scripts' / 'eval_collapse_methods.py')
assert _SPEC is not None
assert _SPEC.loader is not None
collapse_methods = importlib.util.module_from_spec(_SPEC)
sys.modules['eval_collapse_methods'] = collapse_methods
_SPEC.loader.exec_module(collapse_methods)


def _sweep(root: Path, name: str, settings: list[tuple[float, list[dict]]]) -> Path:
    """Write a Leiden-shaped sweep, with one row and one covers file per resolution and each cover node -> labels."""
    run_dir = root / name
    (run_dir / 'covers').mkdir(parents=True)
    (run_dir / 'manifest.json').write_text(json.dumps({
        'dataset': DATASET, 'graph_label': STEM, 'grid': {'resolution': [r for r, _ in settings]}}))
    with (run_dir / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['combination_id', 'resolution', 'gt_omega_mean'])
        writer.writeheader()
        for i, (resolution, covers) in enumerate(settings):
            cid = f'{name}-{i}'
            writer.writerow({'combination_id': cid, 'resolution': resolution, 'gt_omega_mean': ''})
            seeds = [{str(node): labels for node, labels in cover.items()} for cover in covers]
            (run_dir / 'covers' / f'{cid}.json').write_text(json.dumps(seeds))
    return run_dir


def _node_labels(cover: dict[int, list] | None) -> dict[int, list[int]]:
    assert cover is not None
    held: dict[int, list[int]] = {}
    for label, members in cover.items():
        for node in members:
            held.setdefault(node, []).append(int(label))
    return held


@needs_data
def test_a_graphs_sweeps_are_gathered_from_every_root_and_the_planted_cover_scores_as_itself(tmp_path) -> None:
    truth = load_ground_truth(DATASET, 'data')
    planted = _node_labels(truth)
    one_community = {node: [0] for node in planted}
    _sweep(tmp_path / 'a', f'pbase_leiden_{STEM}', [(1.0, [planted, planted])])
    _sweep(tmp_path / 'b', f'pext_leiden_{STEM}', [(4.0, [one_community, one_community])])

    found = collapse_methods.graphs([tmp_path / 'a', tmp_path / 'b'], 'lfr-om2-replicated', 'Leiden')
    assert [d.name for d in found[STEM]] == [f'pbase_leiden_{STEM}', f'pext_leiden_{STEM}']

    record = collapse_methods.measure(STEM, found[STEM], 'data', 42, with_ceiling=False)
    chosen = record['settings'][record['selected']]
    assert chosen['setting'] == {'resolution': 1.0}
    assert chosen['detected']['omega'] == pytest.approx(1.0)
    assert chosen['collapsed']['omega'] < 1.0, 'collapsing the planted cover loses its second memberships'
    assert record['at_selected']['assigned_by_planted'] == {1: 1.0, 2: 2.0}
    assert record['at_selected']['recovery']['membership_recall_overlapping'] == pytest.approx(1.0)
    assert record['settings'][1]['detected']['omega'] == pytest.approx(0.0, abs=1e-9)


@needs_data
def test_a_setting_run_in_two_sweeps_is_refused(tmp_path) -> None:
    planted = _node_labels(load_ground_truth(DATASET, 'data'))
    _sweep(tmp_path / 'a', f'pbase_leiden_{STEM}', [(1.0, [planted])])
    _sweep(tmp_path / 'b', f'pext_leiden_{STEM}', [(1.0, [planted])])
    found = collapse_methods.graphs([tmp_path / 'a', tmp_path / 'b'], 'lfr-om2-replicated', 'Leiden')
    with pytest.raises(ValueError, match='ran in both'):
        collapse_methods.measure(STEM, found[STEM], 'data', 42, with_ceiling=False)


def test_assigned_counts_and_overlapping_memberships_on_a_small_cover() -> None:
    truth = {0: [1, 2, 3], 1: [3, 4, 5]}
    partition = {0: [1, 2, 3], 1: [4, 5]}
    assert collapse_methods.assigned_by_planted(partition, truth) == {1: 1.0, 2: 1.0}
    split = collapse_methods.overlapping_memberships(partition, truth)
    assert split['membership_recall_overlapping'] == pytest.approx(0.5), 'a partition recovers one of node 3s two'
    assert split['membership_precision_overlapping'] is None, 'no node is detected in two communities'
    # matching is many-to-one, so a partition merging both planted communities recovers both of node 3's memberships
    merged = collapse_methods.overlapping_memberships({0: [1, 2, 3, 4, 5]}, truth)
    assert merged['membership_recall_overlapping'] == pytest.approx(1.0)
