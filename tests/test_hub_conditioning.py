"""The hub-handling rules on Enron at 20 seeds and five search depths."""

from __future__ import annotations

import json
from pathlib import Path

from coverchecks.report import sources

C6 = Path('runs/c6')


def test_every_depth_holds_the_six_rules_at_twenty_seeds() -> None:
    for depth, name in sources.HUB_DEPTH_FILES.items():
        payload = sources.run(name)
        assert payload['complete'], depth
        assert len(payload['seeds']) == 20, depth
        arms = sources.hub_arms(name)
        assert len(arms) == 6, depth
        assert {arm.n_seeds for arm in arms} == {20}, depth
        assert all(arm.versus_baseline for arm in arms[1:]), depth


def test_the_shallow_baseline_is_c3s_unweighted_enron_arm_pair_for_pair() -> None:
    """Every seed pair agrees exactly with the unweighted OSLOM configuration of `c3_enron.json`, at the same depth."""
    hub = json.loads((C6 / 'enron_hub_conditioning_r3h3_rule1.json').read_text())['hub_conditioning'][0]
    [c3] = [row for row in sources.run('c3_enron.json') if row['method'] == 'oslom' and row['arm'] == 'unweighted']
    by_pair = {tuple(pair['seeds']): pair['omega'] for pair in c3['agreement_pairs']}
    assert {tuple(pair['seeds']): pair['omega'] for pair in hub['agreement_pairs']} == by_pair


def test_the_tabulated_baseline_matches_the_cover_shape_table() -> None:
    baseline = sources.hub_arms()[0]
    shape = next(s for s in sources.cover_shapes()
                 if s.corpus == 'Enron (internal)' and s.method == 'OSLOM' and s.arm == 'unweighted')
    assert shape.omega is not None
    assert round(baseline.omega, 3) == round(shape.omega, 3)
    assert round(baseline.overlap_pct, 2) == round(shape.overlap_pct, 2)


def test_the_second_connector_fails_the_criterion_at_the_default_depth() -> None:
    """At 10/50 the second connector of the 3/3 depth is placed in five communities, and is no longer a connector."""
    profiles = {depth: {row['node']: row for row in sources.run(sources.HUB_DEPTH_FILES[depth])['profile']}
                for depth in ('3/3', '10/50')}
    node = 'louise.kitchen@enron.com'
    assert profiles['3/3'][node]['is_connector']
    assert profiles['3/3'][node]['placed_in'] == 1
    assert not profiles['10/50'][node]['is_connector']
    assert profiles['10/50'][node]['placed_in'] == 5


def test_the_profile_is_recorded_at_full_precision() -> None:
    """The run rounds touch ratios to four places, and the merge recomputes them from the cover."""
    profile = sources.run(sources.HUB_DEPTH_FILES['3/3'])['profile']
    for row in profile:
        assert row['touch_ratio'] == row['communities_touched'] / row['n_communities']
