"""Tests for the stability analysis on the planted suites.

The first realization's figures are reproduced from the deposited sweeps, and the definitions behind them (which
graphs can be ranked, how ties are read, and what the median setting is) are checked on constructed inputs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from coverchecks.report import sources
from coverchecks.report.criteria.figures import STABILITY_METHODS

_SPEC = importlib.util.spec_from_file_location(
    'analyse_stability_accuracy', Path(__file__).parent.parent / 'scripts' / 'analyse_stability_accuracy.py')
assert _SPEC is not None
assert _SPEC.loader is not None
producer = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(producer)


# --- the first realization's figures, reproduced from the deposited sweeps -------------------
# the first realization alone (`-r0`), and the ten realizations are tested in `tests/test_replicated_suites.py`

R0 = 'lfr-om2-r0'


def test_the_degenerate_regime_is_reproduced() -> None:
    """OSLOM's accuracy and stability on the main suite are means over 15 settings and four graphs per mixing value."""
    expected = {  # mu: (accuracy, stability)
        0.1: (0.894, 0.953), 0.2: (0.886, 0.943), 0.3: (0.855, 0.936), 0.4: (0.824, 0.930),
        0.5: (0.778, 0.925), 0.6: (0.673, 0.842), 0.7: (0.218, 0.561), 0.75: (0.006, 0.588),
        0.8: (0.000, 1.000),
    }
    cells = {c.mu: c for c in sources.stability_regime('OSLOM', R0)}
    assert set(cells) == set(expected)
    for mu, (accuracy, stability) in expected.items():
        assert cells[mu].points == 15 * 4
        assert round(cells[mu].accuracy, 3) == accuracy
        assert round(cells[mu].stability, 3) == stability
    assert round(cells[0.8].k) == 917, 'the cover of about 917 near-singletons'


def test_the_within_method_correlations_are_reproduced() -> None:
    oslom = sources.correlation_summary('OSLOM', R0)
    assert oslom is not None
    assert (oslom.graphs, round(oslom.rho_stability, 2), oslom.stability_negative) == (26, 0.31, 5)
    assert (round(oslom.rho_q_ov, 2), oslom.q_ov_negative) == (-0.01, 13)
    assert (round(oslom.cost_median, 3), round(oslom.cost_max, 3)) == (0.005, 0.077)

    slpa = sources.correlation_summary('SLPA', R0)
    assert slpa is not None
    assert (slpa.graphs, round(slpa.rho_stability, 2), slpa.stability_negative) == (36, 0.79, 7)
    assert (round(slpa.rho_q_ov, 2), slpa.q_ov_negative) == (0.83, 1)
    assert (round(slpa.cost_median, 3), round(slpa.cost_max, 3)) == (0.004, 0.039)

    werw = sources.correlation_summary('OSLOM', R0, control_only=False)
    assert werw is not None
    assert (werw.graphs, round(werw.rho_stability, 2), werw.stability_negative) == (28, 0.37, 7)


def test_the_between_method_choices_are_reproduced() -> None:
    def counts(reduction: str, stratum: str) -> tuple[int, int, int, int]:
        s = sources.choice_summary('OSLOM', 'SLPA', R0, reduction, stratum)
        return s.graphs, s.stability_right, s.q_ov_right, s.both_wrong

    assert counts('best', 'all') == (36, 26, 27, 3)
    assert counts('best', 'detectable') == (20, 20, 17, 0)
    # stability misranks ten graphs, all above mu = 0.5, and Q_ov nine, three of them at mu <= 0.5
    assert counts('best', 'beyond') == (16, 6, 10, 3)
    assert counts('median', 'all') == (36, 28, 29, 2)
    assert counts('median', 'detectable') == (20, 20, 18, 0)


def test_the_rule_drops_one_varying_graph_and_it_is_degenerate() -> None:
    """Of the 27 main-suite graphs on which OSLOM's scores vary, the rule drops one, on which nothing was recovered.

    On that graph 13 of the 15 settings tie on stability, and accuracy is below 0.001 at every setting.
    """
    by_stem: dict[str, list[sources.SettingPoint]] = {}
    for point in sources.setting_points(R0):
        if point.method == 'OSLOM':
            by_stem.setdefault(point.stem, []).append(point)
    varying = {stem for stem, points in by_stem.items()
               if len({p.stability for p in points}) > 1 and len({p.accuracy for p in points}) > 1}
    ranked = {r.stem for r in sources.setting_correlations('OSLOM', R0) if r.ranked}
    assert len(varying) == 27
    assert varying - ranked == {'lfr_mu75_on300_om2'}
    assert max(p.accuracy for p in by_stem['lfr_mu75_on300_om2']) < 1e-3


# --- the definitions, on constructed inputs ---------------------------------------------------


def _row(method: str, stem: str, accuracy: float, stability: float, *, q_ov: float = 0.5,
         mu: float = 0.3, debris: float | None = 0.0, setting: int = 0, arm: str = 'none') -> dict:
    row = {
        'method': method, 'stem': stem, 'mu': mu, 'planted_overlap': 10.0, 'realisation': 0,
        'arm': arm, 'setting': {'threshold': float(setting)}, 'n_seeds': 5,
        'accuracy': accuracy, 'stability': stability, 'q_ov': q_ov, 'k': 20.0, 'overlap_pct': 5.0,
    }
    if debris is not None:
        row['debris_pct'] = debris
    return row


def _write(tmp_path: Path, monkeypatch, rows: list[dict], suite: str = 'lfr-om2') -> None:
    (tmp_path / sources.STABILITY_SUITES[suite]).write_text(json.dumps({'rows': rows}))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)


def test_two_distinct_values_cannot_be_ranked(tmp_path: Path, monkeypatch) -> None:
    """With two distinct values, Spearman's rho is a two-group split and returns +-1 on almost any input."""
    rows = [_row('OSLOM', 'g', a, s, setting=i)
            for i, (a, s) in enumerate([(0.1, 0.6), (0.2, 0.6), (0.3, 1.0), (0.4, 1.0)])]
    _write(tmp_path, monkeypatch, rows)
    [correlation] = sources.setting_correlations('OSLOM')
    assert correlation.rho_stability is None
    assert not correlation.ranked
    assert sources.correlation_summary('OSLOM') is None


def test_a_perfect_ranking_is_plus_one_and_costs_nothing(tmp_path: Path, monkeypatch) -> None:
    rows = [_row('OSLOM', 'g', a, a, q_ov=-a, setting=i) for i, a in enumerate([0.2, 0.5, 0.9])]
    _write(tmp_path, monkeypatch, rows)
    [correlation] = sources.setting_correlations('OSLOM')
    assert correlation.rho_stability == pytest.approx(1.0)
    assert correlation.rho_q_ov == pytest.approx(-1.0)
    assert correlation.selection_cost == 0.0


def test_settings_tied_on_stability_are_averaged(tmp_path: Path, monkeypatch) -> None:
    """Stability cannot choose between settings tied on it, so the selection cost averages their accuracy."""
    rows = [_row('OSLOM', 'g', a, s, setting=i)
            for i, (a, s) in enumerate([(0.9, 0.8), (0.5, 0.95), (0.3, 0.95), (0.7, 0.7)])]
    _write(tmp_path, monkeypatch, rows)
    [correlation] = sources.setting_correlations('OSLOM')
    assert correlation.selection_cost == pytest.approx(0.9 - (0.5 + 0.3) / 2)


def test_the_control_arm_is_the_default(tmp_path: Path, monkeypatch) -> None:
    rows = [_row('OSLOM', 'g', 0.5, 0.5, setting=0),
            _row('OSLOM', 'g', 0.9, 0.9, setting=0, arm='reinforced/both/k20/degree')]
    _write(tmp_path, monkeypatch, rows)
    assert len(sources.setting_points()) == 1
    assert len(sources.setting_points(control_only=False)) == 2


def test_the_median_setting_is_the_upper_median(tmp_path: Path, monkeypatch) -> None:
    """Of four settings, the median setting is the third by accuracy, as `sources._median` takes it."""
    rows = [_row('OSLOM', 'g', a, s, setting=i)
            for i, (a, s) in enumerate([(0.1, 0.4), (0.2, 0.3), (0.3, 0.2), (0.4, 0.1)])]
    _write(tmp_path, monkeypatch, rows)
    points = sources.setting_points()
    assert sources._reduced(points, 'median') == (0.3, 0.2, 0.5)  # noqa: SLF001
    assert sources._reduced(points, 'best') == (0.4, 0.1, 0.5)  # noqa: SLF001
    with pytest.raises(ValueError, match='unknown reduction'):
        sources._reduced(points, 'worst')  # noqa: SLF001


def test_a_choice_is_scored_against_the_more_accurate_method(tmp_path: Path, monkeypatch) -> None:
    rows = [
        # stability picks OSLOM, which is right, and Q_ov picks SLPA, which is wrong
        _row('OSLOM', 'right', 0.9, 0.9, q_ov=0.1), _row('SLPA', 'right', 0.5, 0.5, q_ov=0.6),
        # both pick OSLOM, which is wrong
        _row('OSLOM', 'wrong', 0.2, 0.9, q_ov=0.9), _row('SLPA', 'wrong', 0.4, 0.5, q_ov=0.5),
        # equally accurate: neither choice can be wrong, and the graph is not counted
        _row('OSLOM', 'tie', 1.0, 1.0), _row('SLPA', 'tie', 1.0, 0.8),
    ]
    _write(tmp_path, monkeypatch, rows)
    summary = sources.choice_summary()
    assert (summary.graphs, summary.ties) == (2, 1)
    assert (summary.stability_right, summary.q_ov_right, summary.both_wrong) == (1, 0, 1)


def test_the_strata_split_at_the_competence_boundary(tmp_path: Path, monkeypatch) -> None:
    rows = [_row(m, f'g{mu}', 0.5 + (m == 'OSLOM') * 0.1, 0.5, mu=mu)
            for mu in (0.5, 0.6) for m in ('OSLOM', 'SLPA')]
    _write(tmp_path, monkeypatch, rows)
    assert sources.choice_summary(stratum='detectable').graphs == 1
    assert sources.choice_summary(stratum='beyond').graphs == 1


def test_debris_without_covers_is_absent_not_zero(tmp_path: Path, monkeypatch) -> None:
    _write(tmp_path, monkeypatch, [_row('OSLOM', 'g', 0.5, 0.5, debris=None)])
    [cell] = sources.stability_regime('OSLOM')
    assert cell.debris_pct is None


# --- the producer -------------------------------------------------------------------------------


def test_the_producer_names_the_control_arm_none() -> None:
    assert producer.arm_label("{'werw': 'none'}") == 'none'
    assert producer.arm_label(None) == 'none'
    assert producer.arm_label(
        "{'werw': 'reinforced', 'werw_traversal': 'both', 'werw_kappa': 20, 'werw_source': 'degree'}",
    ) == 'reinforced/both/k20/degree'


def test_the_producer_reads_debris_as_the_paper_defines_it() -> None:
    """The share of very small communities, of at most five members, is averaged over seeds."""
    big = {str(n): [0] for n in range(30)}
    seed_a = {**big, '30': [1], '31': [1]}           # communities of 30 and two members, half of them very small
    seed_b = {**big, '30': [0, 1], '31': [2], '32': []}  # communities of 31, one, and one member, and node 32 unplaced
    shape = producer.cover_shape([seed_a, seed_b])
    assert shape['debris_pct'] == pytest.approx((50.0 + 200 / 3) / 2)
    assert shape['k_above_floor'] == pytest.approx(1.0)
    assert shape['placed'] == pytest.approx(32.0)
    assert shape['largest'] == pytest.approx((30 + 31) / 2)


def test_the_producer_reads_the_suites_compare_methods_defines() -> None:
    """The suites are read from `compare_methods.py`, not restated."""
    cm = producer._compare_methods()  # noqa: SLF001
    for suite, name in sources.STABILITY_SUITES.items():
        assert cm.SUITES[f'{suite}-replicated']['out'].replace('method_comparison', 'stability_accuracy') == name
    for suite, name in sources.FIRST_REALISATION_STABILITY.items():
        assert cm.SUITES[suite.removesuffix('-r0')]['out'].replace('method_comparison', 'stability_accuracy') == name
    for suite, name in sources.REALDATA_CONFIG_SUITES.items():
        assert cm.SUITES[f'{suite}-realdata']['out'].replace('method_comparison', 'stability_accuracy') == name


def test_the_deposited_files_carry_both_methods_on_every_graph() -> None:
    for suite in (*sources.STABILITY_SUITES, *sources.FIRST_REALISATION_STABILITY):
        points = sources.setting_points(suite)
        graphs = 36 if suite.endswith('-r0') else 360
        for method in STABILITY_METHODS:
            assert len({p.stem for p in points if p.method == method}) == graphs, (suite, method)
        # every sweep kept its covers or recorded their shape itself
        assert all(p.debris_pct is not None for p in points), suite
