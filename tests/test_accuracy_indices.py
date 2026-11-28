"""The accuracy indices: what a partition index loses on a cover, Omega's terms and exact values, and the index audit.

The index audit re-reads the method comparison under all three accuracy indices.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest

from coverchecks.metrics.overlapping_modularity import BELONGING_FORMS, _belonging_factor
from coverchecks.report import sources


def _accuracy_measures(bins: list[dict]) -> dict:
    overall = {
        'bin': 'every cell',
        'cells': sum(b['cells'] for b in bins),
        'overlap_pct': 20.0, 'ari': 0.5, 'omega': 0.55, 'gap': 0.05,
    }
    return {'cells': overall['cells'], 'overall': overall, 'bins': bins}


def test_the_measure_gap_grows_with_the_overlap_being_discarded(
    tmp_path: Path, monkeypatch,
) -> None:
    """Omega's gap over the Adjusted Rand index grows with the overlap (criteria paper, Section 5.4)."""
    bins = [
        {'bin': 'at most 1', 'cells': 13, 'overlap_pct': 0.7,
         'ari': 0.6504, 'omega': 0.6540, 'gap': 0.0035},
        {'bin': 'more than 10', 'cells': 429, 'overlap_pct': 36.5,
         'ari': 0.4382, 'omega': 0.5129, 'gap': 0.0747},
    ]
    (tmp_path / 'accuracy_measures.json').write_text(json.dumps(_accuracy_measures(bins)))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    bands, overall = sources.measure_gap()
    assert [b.band for b in bands] == ['at most 1', 'more than 10']
    assert bands[-1].gap > bands[0].gap
    assert overall.cells == sum(b.cells for b in bands)


def test_the_measure_gap_is_missing_loudly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(sources.MissingResultError, match=r'compare_accuracy_measures\.py'):
        sources.measure_gap()


def test_an_unknown_belonging_form_is_refused() -> None:
    """An unknown form such as `'uniform'` raises rather than falling back to another form."""
    assert _belonging_factor('product')(1 / 3) == pytest.approx(1 / 3)
    assert _belonging_factor('logistic')(1 / 3) < 1e-4
    with pytest.raises(ValueError, match='unknown belonging form'):
        _belonging_factor('uniform')
    assert set(BELONGING_FORMS) == {'product', 'logistic'}


def test_pair_sharing_barely_rises_with_planted_overlap() -> None:
    """The planted cover's pair sharing barely rises with the overlap, so it does not explain Omega's downturn."""
    pairs = {c.planted_overlap: c.planted['pair_share'] for c in sources.omega_terms_cells('lfr-om2', 'all')}
    assert pairs[50.0] - pairs[0.0] < 0.05, 'the measurement behind the refusal: pair sharing barely rose'


def test_the_exact_values_replace_estimates_they_barely_move() -> None:
    """The merged rows keep the sampled estimate as recorded, and the exact value lies within 0.002 of it."""
    for name in ('c3_enron.json', 'c3_enron_full.json'):
        for row in sources.run(name):
            if row.get('omega_method') != 'moments':
                continue
            assert row['omega_sampled_boot_low'] <= row['omega_mean'] <= row['omega_sampled_boot_high']
            assert abs(row['omega_mean'] - row['omega_sampled_mean']) < 0.002


def test_the_turn_and_the_collapse_are_both_properties_of_omega() -> None:
    """The margin's downturn at 50 percent planted overlap and its collapse at three memberships are Omega's alone.

    The two findings are those of the criteria paper's Sections 6.2 and 8.3.
    """
    shapes = {(s.suite, s.index): s for s in sources.index_margin_shapes()}

    # on the main suite the margin turns under Omega and under neither other index
    assert shapes['om2', 'omega'].turns
    assert shapes['om2', 'onmi_max'].monotone
    assert shapes['om2', 'f1'].monotone

    # at the three-membership suite's highest overlap level the mean margin collapses under Omega alone
    # over ten realizations the graphs straddle zero under every index, so the signs are read on the first realization
    cells = {c.index: c for c in sources.index_margins()
             if c.suite == 'om3' and c.planted_overlap == 50}
    assert abs(cells['omega'].margin) < 0.01
    assert min(cells['onmi_max'].margin, cells['f1'].margin) > 10 * abs(cells['omega'].margin)
    with sources.first_realisation():
        first = {c.index: c for c in sources.index_margins() if c.suite == 'om3' and c.planted_overlap == 50}
    assert first['omega'].positive < first['omega'].graphs
    assert first['omega'].margin_min < 0
    for index in ('onmi_max', 'f1'):
        assert first[index].positive == first[index].graphs, index
        assert first[index].margin_min > 0, index


def test_the_index_audit_reproduces_the_comparison_s_margins() -> None:
    """The index audit's Omega margins equal the method comparison's, entry by entry, on one realization and on all ten.

    The two are computed by different scripts from different result files.
    """
    families = {'om2': 'lfr-om2', 'om3': 'lfr-om3'}
    for realisation_zero in (False, True):
        published = {(c.suite, c.planted_overlap): c.margin
                     for c in sources.generalisation(first_realisation=realisation_zero)}
        with sources.first_realisation() if realisation_zero else contextlib.nullcontext():
            cells = [c for c in sources.index_margins() if c.index == 'omega']
        for cell in cells:
            assert cell.margin == pytest.approx(published[families[cell.suite], cell.planted_overlap], abs=1e-12)
    pooled = {(c.suite, c.planted_overlap): c.margin for c in sources.generalisation()}
    for level in (10.0, 30.0, 50.0):
        assert pooled['lfr-om2', level] > 0, level


def test_selecting_each_index_on_itself_changes_nothing_the_audit_rests_on() -> None:
    """The index audit's findings hold whether Omega or each index itself selects the settings."""
    cells = sources.index_margins()
    # with the baseline's extended grid (`pext_`) the other two indices' three-membership columns change shape between
    # the two selections, so only their last entry is checked
    def column(suite: str, index: str, field: str) -> list[float]:
        return [getattr(c, field) for c in sorted(cells, key=lambda c: c.planted_overlap)
                if c.suite == suite and c.index == index and c.planted_overlap > 0]
    for field in ('margin', 'margin_own'):
        omega = column('om2', 'omega', field)
        assert omega[1] > max(omega[0], omega[2]), 'the turn under Omega'
        for index in ('onmi_max', 'f1'):
            rise = column('om2', index, field)
            assert rise == sorted(rise), (index, field, 'the monotone rise of the other two')
            collapse = abs(column('om3', 'omega', field)[-1])
            assert collapse < 0.01, 'Omega collapses at 50 per cent'
            assert column('om3', index, field)[-1] > 10 * collapse, 'positive where Omega collapses'


def test_the_audit_does_not_overreach_past_the_findings_it_measured() -> None:
    """On each real graph the two methods rank the same under all three indices (comparison paper, Section 6.3).

    The ranking holds at the best setting and at the median.
    """
    for corpus in sources.TRANSFER_CORPORA:
        rows = {row.method: row for row in sources.transfer(corpus)}
        assert len(rows) == 2, (corpus, sorted(rows))
        winner, loser = sorted(rows.values(), key=lambda r: -r.best['omega'])
        for metric in sources.TRANSFER_METRICS:
            assert winner.best[metric] > loser.best[metric], (corpus, metric)
            assert winner.median[metric] > loser.median[metric], (corpus, metric)
