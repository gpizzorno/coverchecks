"""Tests for the DC-SBM's default reading in the comparison files.

The DC-SBM is fitted flat and nested (`coverchecks/methods/dcsbm.py`), and its default reading on each graph is the
model with the shorter description (`DEFAULT_BY_CRITERION` in `scripts/compare_methods.py`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'
SUITES = ('method_comparison_replicated.json', 'method_comparison_sbm_replicated.json',
          'method_comparison_lfr50k_replicated.json')


def _sweep_rows() -> dict[str, list[dict[str, str]]]:
    rows = {}
    for path in RUNS.glob('pdcs_dcsbm_*/results.csv'):
        records = list(csv.DictReader(path.open()))
        rows[records[0]['graph_label']] = records
    return rows


@pytest.mark.parametrize('name', SUITES)
def test_the_default_is_the_model_with_the_shorter_description(name: str) -> None:
    path = RUNS / name
    if not path.exists():
        pytest.skip(f'{name} not under runs/')  # ty: ignore[too-many-positional-arguments]
    sweeps = _sweep_rows()
    rows = [row for row in json.loads(path.read_text())['rows'] if row['method'] == 'DC-SBM']
    assert rows, f'{name} has no DC-SBM rows'
    for row in rows:
        records = sweeps[row['stem']]
        shorter = min(records, key=lambda record: float(record['dcsbm_dl_mean']))
        assert row['default_setting'] == {'model': shorter['model']}, row['stem']
        assert row['gt_omega_default'] == pytest.approx(float(shorter['gt_omega_mean'])), row['stem']
        assert row['gt_omega'] == pytest.approx(max(float(record['gt_omega_mean']) for record in records))


def test_the_nested_model_is_shorter_on_every_graph_of_50000_nodes() -> None:
    path = RUNS / 'method_comparison_lfr50k_replicated.json'
    if not path.exists():
        pytest.skip('lfr50k comparison not under runs/')  # ty: ignore[too-many-positional-arguments]
    rows = [row for row in json.loads(path.read_text())['rows'] if row['method'] == 'DC-SBM']
    assert len(rows) == 72
    assert all(row['default_setting'] == {'model': 'nested'} for row in rows)


def test_the_dc_sbm_is_read_as_a_control_and_only_where_asked_for() -> None:
    from coverchecks.report import sources  # noqa: PLC0415

    assert sources.SECOND_BASELINES == ('Infomap', 'DC-SBM')
    assert sources.PENDING_CONTROLS == ()
    assert all(score.method != 'DC-SBM' for score in sources.method_scores('lfr-om2'))
    assert all(row.method != 'DC-SBM' for row in sources.transfer_methods('wiki-topcats'))
    assert any(row.method == 'DC-SBM' for row in sources.transfer_methods('wiki-topcats', controls=True))
