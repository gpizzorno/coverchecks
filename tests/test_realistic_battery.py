"""The real-weight suite, whose planted weights are drawn from the real datasets' own, and the findings it supports."""

from __future__ import annotations

from collections import defaultdict

from coverchecks.report import sources


def _rows() -> dict[str, list[sources.WeightFamilyRow]]:
    rows: dict[str, list[sources.WeightFamilyRow]] = defaultdict(list)
    for row in sources.weight_family_rows():
        rows[row.family].append(row)
    return rows


def test_the_power_law_family_is_c1s_battery_cell_for_cell() -> None:
    """The power-law family is the weighted suite read with its controls, and its two main configurations match it."""
    c1 = sources.run(sources.WEIGHTED_BATTERY)
    fields = c1['fields']
    reference = {(cell['method'], cell['graph'], cell['realisation'], tuple(sorted(cell['setting'].items()))): cell
                 for cell in c1['cells']}
    pairs = [pair for method in ('OSLOM', 'Leiden') for pair in sources.realistic_battery('power law', None, None, method)]
    assert len(pairs) == len(reference)
    for pair in pairs:
        cell = reference[(pair.method, pair.graph, pair.realisation, pair.setting)]
        for arm, values in (('unweighted', pair.unweighted), ('weighted', pair.weighted)):
            assert {name: cell[arm][fields.index(name)] for name in values} == values


def test_the_families_differ_in_their_weights_alone() -> None:
    """Every view that does not read the weights is identical across families, on one topology and one set of seeds.

    Q_dwo is read on the graph's own weights in both configurations, so it alone may differ in the unweighted one.
    """
    seen: dict[tuple, set[tuple]] = defaultdict(set)
    for pair in sources.realistic_battery(None, None, None):
        topology = pair.graph.split('_lfr_')[-1] if '_lfr_' in pair.graph else pair.graph.removeprefix('wlfr_')
        unweighted = tuple(value for name, value in pair.unweighted.items() if name != 'q_dwo_w')
        assert pair.constant is not None
        constant = tuple(value for name, value in pair.constant.items() if name != 'q_dwo_w')
        seen[(topology, pair.realisation, pair.setting)].add((unweighted, constant))
    assert len(seen) == 16 * 10 * 30
    assert all(len(views) == 1 for views in seen.values())


def test_every_family_has_every_realisation_including_the_unprefixed_first() -> None:
    """The first realization of these suites has no `r00_` prefix, and a reader that missed it would count 144."""
    for row in sources.weight_family_rows():
        assert row.graphs == 160, (row.family, row.tilt)
        pairs = sources.realistic_battery(row.family, row.tilt)
        assert {pair.realisation for pair in pairs} == set(range(10))


def test_the_enron_and_advogato_samples_span_the_contrasts_the_text_states() -> None:
    rows = _rows()
    assert [row.tilt for row in rows['Enron']] == [0.2, 0.3, 0.5]
    assert [row.tilt for row in rows['Advogato']] == [0.0, 0.1, 0.2, 0.3, 0.5]
    assert max(row.contrast[1] for row in rows['Advogato']) < 1.25
    assert max(row.contrast[1] for row in rows['Enron']) > 2.5


def test_withholding_the_weights_is_the_more_accurate_under_every_kind_of_weight() -> None:
    """Withholding the weights is more accurate whatever their distribution (criteria paper, Section 7.1)."""
    for row in sources.weight_family_rows():
        assert row.unweighted_better > 3 * row.weighted_better, (row.family, row.tilt)
        assert row.gain > 0, (row.family, row.tilt)


def test_a_stability_gain_like_enrons_is_rare_where_the_weights_carry_the_communities() -> None:
    """Under power-law and Enron weights such gains are under one percent of entries (criteria paper, Section 5.3)."""
    rows = _rows()
    for family in ('power law', 'Enron'):
        gains = sum(row.stability_gains for row in rows[family])
        cells = sum(row.cells for row in rows[family])
        assert gains / cells < 0.01, family


def test_where_the_weights_barely_separate_the_communities_such_gains_mislead() -> None:
    """Under Advogato's levels such gains are common and mark the less accurate one (criteria paper, Section 5.3)."""
    rows = _rows()['Advogato']
    gains = sum(row.stability_gains for row in rows)
    assert gains > 1000
    assert sum(row.stability_gains_right for row in rows) / gains < 0.05
    assert all(0.4 < row.against['omega'] / row.unweighted_better < 0.6 for row in rows)


def test_gains_the_code_path_does_not_produce_mark_the_less_accurate_configuration() -> None:
    """Gains of Enron's kind mark the less accurate configuration under every reading (criteria paper, Section 5.3)."""
    for reading in sources.OWN_WEIGHT_GAIN_READINGS:
        counts = sources.own_weight_gains(reading)
        cells = sum(n for n, _ in counts.values())
        right = sum(r for _, r in counts.values())
        assert cells > 20, reading
        assert right / cells < 0.05, reading


def test_the_threshold_is_enrons_own_gain() -> None:
    """The planted entries are counted against Enron's own stability gain, not a rounded stand-in."""
    difference = sources.weight_view('Enron (internal)', 'oslom', 'real').versus_unweighted['omega'][0]  # ty: ignore[not-subscriptable]
    assert sources.enron_stability_gain() == difference
    assert 0.09 < difference < 0.10


def test_q_dwo_follows_the_weights_and_stability_does_not_follow_flat_ones() -> None:
    """With Enron's weights Q_dwo nearly always prefers the less accurate one (criteria paper, Section 7.2)."""
    for row in _rows()['Enron']:
        assert row.against['q_dwo_w'] / row.unweighted_better > 0.95
        assert row.against['omega'] / row.unweighted_better < 0.2
