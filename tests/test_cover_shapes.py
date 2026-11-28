"""Tests of the reference-free diagnostics on the real graphs, and of their reproduction across machines."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverchecks import diagnostics
from coverchecks.report import sources
from coverchecks.report.criteria import tables as criteria_tables_module

# the file the shape table reads the internal Enron graph from
_ENRON_FILE = next(name for (name, _), corpus in sources.SHAPE_ROWS.items() if corpus == 'Enron (internal)')


def _arm(method: str, arm: str, **fields) -> dict:
    row = {
        'graph': 'enron', 'method': method, 'arm': arm, 'threshold': 0.1,
        'k': 100.0, 'k_above_floor': 50.0, 'debris_pct': 10.0, 'median_size': 20.0,
        'overlap_pct': 5.0, 'memberships_per_node': 1.05, 'n_nodes': 1000, 'max_size': 200.0,
        'ov_modularity': 0.3, 'dq_modularity': 0.4, 'lq_modularity': 0.1,
        'omega_mean': 0.5, 'onmi_max_mean': 0.6,
    }
    row.update(fields)
    return row


def test_a_skipped_stability_figure_carries_its_reason(tmp_path: Path, monkeypatch) -> None:
    """A skipped Omega is a measurement, recorded with its reason rather than left blank."""
    degenerate = _arm('slpa', 'unweighted', threshold=sources.SHARED_SLPA_THRESHOLD)
    del degenerate['omega_mean'], degenerate['onmi_max_mean']
    degenerate['stability_skipped'] = 'degenerate cover'
    (tmp_path / _ENRON_FILE).write_text(
        json.dumps([_arm('oslom', 'unweighted'), degenerate]),
    )
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    shapes = {s.method: s for s in sources.cover_shapes()}
    assert shapes['OSLOM'].omega == 0.5
    assert shapes['SLPA'].omega is None
    assert shapes['SLPA'].stability_skipped == 'degenerate cover'


def test_the_superseded_onmi_column_is_refused_rather_than_read(tmp_path: Path, monkeypatch) -> None:
    """A row with LFK's `onmi_mean` and no `onmi_max_mean` is refused, not read as NMI_max.

    LFK is rejected because it does not reach zero for unrelated covers (criteria paper, Section 3.3).
    """
    stale = _arm('oslom', 'unweighted')
    del stale['onmi_max_mean']
    stale['onmi_mean'] = 0.6
    (tmp_path / _ENRON_FILE).write_text(json.dumps([stale]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(sources.MissingResultError, match='onmi_max_mean'):
        sources.cover_shapes()


def test_a_row_with_neither_onmi_column_is_an_absence_not_an_error(tmp_path: Path, monkeypatch) -> None:
    """A row whose stability was skipped has no NMI_max either, which is a measurement, not a stale file."""
    skipped = _arm('oslom', 'unweighted')
    del skipped['omega_mean'], skipped['onmi_max_mean']
    skipped['stability_skipped'] = 'degenerate cover'
    (tmp_path / _ENRON_FILE).write_text(json.dumps([skipped]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.cover_shapes()[0].onmi is None


def test_only_the_shared_slpa_threshold_is_reported(tmp_path: Path, monkeypatch) -> None:
    """SLPA is reported only at the threshold shared by every dataset."""
    rows = [
        _arm('slpa', 'unweighted', threshold=t)
        for t in (0.1, sources.SHARED_SLPA_THRESHOLD, 0.2)
    ]
    (tmp_path / _ENRON_FILE).write_text(json.dumps(rows))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    shapes = sources.cover_shapes()
    assert len(shapes) == 1


def test_the_shape_thresholds_match_the_battery_that_measured_them() -> None:
    """The sources package restates the diagnostics' size thresholds rather than importing them."""
    assert (sources.DEBRIS_SIZE, sources.SIZE_FLOOR) == (
        diagnostics.DEBRIS_SIZE,
        diagnostics.SIZE_FLOOR,
    )


def test_no_diagnostics_at_all_names_the_files_expected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(sources.MissingResultError, match=_ENRON_FILE.replace('.', r'\.')):
        sources.cover_shapes()


def test_every_real_data_corpus_is_measured_at_one_search_depth() -> None:
    """`tab:cover-shape` measures OSLOM at one search depth on every dataset."""
    depths: dict[str, set] = {}
    for name, corpus in sources.DIAGNOSTIC_ARMS.items():
        # some files hold only the gridless methods, and the search depth is OSLOM's alone
        depths.setdefault(corpus, set()).update(
            row.get('oslom_runs') for row in sources.run(name) if row['method'] == 'oslom')
    assert all(len(seen) == 1 for seen in depths.values()), depths
    assert len({seen.pop() for seen in depths.values()}) == 1, depths


def _rho(quantity_index: int, instrument: str, cut: str) -> float:
    """Return one coefficient of `tab:shape-drivers`, by the row's position in SHAPE_QUANTITIES."""
    label = sources.SHAPE_QUANTITIES[quantity_index][0]
    return next(d for d in sources.shape_drivers() if d.quantity == label).rho[instrument][cut][0]


def test_stability_falls_with_substantive_communities_and_with_overlap() -> None:
    """The shape correlations of `tab:shape-drivers` have the signs of the criteria paper's Section 8.1.

    Stability falls with the substantive community count and Q_ov does not, overlap runs against stability pooled
    and within every method, and stability rises with Q_ov within OSLOM and falls with it within SLPA.
    """
    substantive_omega, substantive_qov = _rho(0, 'omega', 'pooled'), _rho(0, 'q_ov', 'pooled')
    assert substantive_omega < 0 < substantive_qov

    overlap = {s: _rho(3, 'omega', s) for s in ('pooled', 'OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN')}
    assert max(overlap.values()) < 0, 'the footnote says overlap runs against stability everywhere'
    agree_oslom, agree_slpa = _rho(5, 'omega', 'OSLOM'), _rho(5, 'omega', 'SLPA')
    assert agree_oslom > 0 > agree_slpa


def test_the_unrestricted_graph_is_where_the_criteria_separate() -> None:
    """Only on the unrestricted Enron graph do stability and Q_ov move oppositely between OSLOM's two configurations.

    A bootstrap over the shared seeds resolves every one of OSLOM's stability differences and none of SLPA's, so only
    OSLOM's directions are read.
    """
    shapes = sources.cover_shapes()
    for corpus in {s.corpus for s in shapes}:
        versus = sources.weight_view(corpus, 'slpa', 'real').versus_unweighted
        assert versus is not None
        assert versus['omega'][1] <= 0 <= versus['omega'][2], corpus
        versus = sources.weight_view(corpus, 'oslom', 'real').versus_unweighted
        assert versus is not None
        assert not versus['omega'][1] <= 0 <= versus['omega'][2], corpus
        u, w = (next(s for s in shapes if (s.corpus, s.method, s.arm) == (corpus, 'OSLOM', arm))
                for arm in ('unweighted', 'weighted'))
        assert w.omega is not None
        assert u.omega is not None
        opposite = (w.omega - u.omega) * (w.q_ov - u.q_ov) < 0
        assert opposite == (corpus == 'Enron (full)'), corpus


def test_four_diagnostics_favour_the_weighted_configuration_on_internal_enron() -> None:
    """The reference-free diagnostics have four measures, amongst them Q_dwo on real weights, and neither Q_d nor Q_lr.

    All four favour the weighted configuration on internal Enron. Counted as instruments, three do with Q_dwo scored
    on the graph's own weights, and two with unit weights.
    """
    measures = [field for field, _ in criteria_tables_module.BLIND_MEASURES]
    assert 'q_d' not in measures
    assert 'q_lr' not in measures
    assert 'q_dwo_w' in measures
    shapes = [s for s in sources.cover_shapes() if s.method == 'OSLOM' and 'Enron' in s.corpus]
    per_corpus = {}
    for corpus in {s.corpus for s in shapes}:
        arms = [s for s in shapes if s.corpus == corpus]
        best = [max(arms, key=lambda s, f=field: getattr(s, f)).arm for field in measures]
        per_corpus[corpus] = best.count('weighted')
    assert per_corpus['Enron (internal)'] == len(measures), 'all four agree on the internal graph'
    assert len(measures) == 4
    counts = {(c.corpus, c.bookkeeping): c for c in sources.battery_counts()}
    own = counts['Enron (internal)', 'instruments, own-weight Q_dwo']
    unit = counts['Enron (internal)', 'instruments, unit-weight Q_dwo']
    assert (own.weighted, unit.weighted) == (3, 2)


def test_the_diagnostics_agree_on_internal_enron_and_not_on_the_full_graph() -> None:
    """The four reference-free diagnostics agree on internal Enron, and not on the full graph."""
    measures = [field for field, _ in criteria_tables_module.BLIND_MEASURES]
    shapes = [s for s in sources.cover_shapes() if s.method == 'OSLOM' and 'Enron' in s.corpus]
    def preferred(corpus: str) -> list[str]:
        arms = [s for s in shapes if s.corpus == corpus]
        return [max(arms, key=lambda s, f=field: getattr(s, f)).arm for field in measures]
    assert preferred('Enron (internal)') == ['weighted'] * len(measures)
    assert preferred('Enron (full)') != ['weighted'] * len(measures), 'the sentences would no longer need a scope'


def test_the_drift_across_architectures_is_below_the_seed_spread() -> None:
    r"""OSLOM's stability drifts across machines by under a fifth of its seed spread (criteria paper, Section 9.4)."""
    laptop = sources.run('enron_oslom_uw_laptop.json')[0]
    cluster = next(row for row in sources.run('enron_diagnostics.json')
                   if row['method'] == 'oslom' and row['arm'] == 'unweighted')

    across = abs(laptop['omega_mean'] - cluster['omega_mean'])
    spread = cluster['omega_mean'] - cluster['omega_min']
    assert across * 5 < spread


def test_the_cross_architecture_run_is_from_the_other_machine() -> None:
    """Every derived column differs between the two machines' runs, not only Omega (criteria paper, Section 9.4)."""
    laptop = sources.run('enron_oslom_uw_laptop.json')[0]
    cluster = next(row for row in sources.run('enron_diagnostics.json')
                   if row['method'] == 'oslom' and row['arm'] == 'unweighted')
    for field in ('k', 'debris_pct', 'max_size', 'omega_mean'):
        assert laptop[field] != cluster[field], field
