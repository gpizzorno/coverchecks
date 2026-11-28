"""Hub placement and hub removal on Enron, and the search-depth ladder that checks the verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coverchecks.report import common, sources
from coverchecks.report.comparison import tables as comparison_tables_module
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


def test_every_hub_rule_is_named_for_the_paper(monkeypatch) -> None:
    """The stored labels carry a percent sign and a bare relation, which LaTeX would drop, so each has a printed one."""
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))

    assert all(arm.arm in common.HUB_LABELS for arm in sources.hub_arms())
    assert all(row.suite in comparison_tables_module.INERTNESS_ROWS for row in sources.inertness())


def test_hub_arms_read_the_reported_depth_by_default(tmp_path, monkeypatch) -> None:
    (tmp_path / sources.HUB_SOURCES[0]).write_text(json.dumps({
        'hub_conditioning': [{
            'arm': 'full graph (baseline)', 'k': 9.0, 'debris_pct': 1.0, 'overlap_pct': 2.0,
            'hub_memberships': 3.0, 'stability_omega': 0.5,
            'ov_modularity': 0.4, 'dq_modularity': 0.3,
        }],
    }))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    arms = sources.hub_arms()
    assert len(arms) == 1
    assert arms[0].hub_memberships == 3.0


def _hub(node: str, *, memberships: int = 1, sizes=(100,), ids=None) -> dict:
    hub = {'node': node, 'degree': 1000, 'n_memberships': memberships,
           'community_sizes': list(sizes)}
    if ids is not None:
        hub['community_ids'] = list(ids)
    return hub


def _hub_arm(method: str, arm: str, hubs: list[dict], unplaced: int = 0, **fields) -> dict:
    row = _arm(method, arm, **fields)
    row['hubs'] = hubs
    row['unplaced_hubs'] = unplaced
    return row


def test_hub_placements_cover_every_arm(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'unweighted', [_hub('a@x'), _hub('b@x')]),
        _hub_arm('oslom', 'weighted', [_hub('a@x'), _hub('b@x')]),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    hubs = sources.hub_placements()
    assert len(hubs) == 4
    assert {h.arm for h in hubs} == {'unweighted', 'weighted'}
    assert sources.unplaced_hub_count() == 0


def test_a_hub_reports_its_largest_community(tmp_path: Path, monkeypatch) -> None:
    """The diagnostics store a hub's community sizes largest first, and the emitter reads the first."""
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'unweighted', [_hub('a@x', memberships=3, sizes=(702, 191, 176))]),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    hub = sources.hub_placements()[0]
    assert (hub.largest, hub.memberships) == (702, 3)


def test_shared_community_needs_labels_not_equal_sizes(tmp_path: Path, monkeypatch) -> None:
    """Two hubs in communities of equal size may be in different communities."""
    unlabelled = [_hub('a@x', sizes=(1303,)), _hub('b@x', sizes=(1303,))]
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'weighted', unlabelled),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.hubs_sharing_one_community(sources.hub_placements()) is None


def test_shared_community_is_resolved_by_label(tmp_path: Path, monkeypatch) -> None:
    labelled = [
        _hub('a@x', sizes=(1303,), ids=('c7',)),
        _hub('b@x', sizes=(1303,), ids=('c7',)),
        _hub('c@x', sizes=(1303,), ids=('c9',)),
    ]
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'weighted', labelled),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.hubs_sharing_one_community(sources.hub_placements()) == (2, 1303)


def test_no_sharing_and_no_labels_are_different_answers(tmp_path: Path, monkeypatch) -> None:
    """Labelled hubs that share no community give (0, 0), where hubs without labels give `None`."""
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'unweighted', [
            _hub('a@x', sizes=(702,), ids=('c1',)),
            _hub('b@x', sizes=(127,), ids=('c2',)),
        ]),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    assert sources.hubs_sharing_one_community(sources.hub_placements()) == (0, 0)


def test_an_unknown_corpus_lists_the_measured_ones(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    for call in (sources.hub_placements, sources.unplaced_hub_count, sources.corpus_nodes):
        with pytest.raises(ValueError, match='unknown corpus'):
            call('a graph nobody measured')


def test_arms_disagreeing_on_the_node_count_are_refused(tmp_path: Path, monkeypatch) -> None:
    """Expressing a community size as a fraction of the graph needs one graph, not two."""
    (tmp_path / _ENRON_FILE).write_text(json.dumps([
        _hub_arm('oslom', 'unweighted', [_hub('a@x')], n_nodes=21510),
        _hub_arm('oslom', 'weighted', [_hub('a@x')], n_nodes=85741),
    ]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(ValueError, match='disagree on the node count'):
        sources.corpus_nodes()


def test_every_hub_name_is_internal_so_the_domain_can_be_stripped(monkeypatch) -> None:
    """The emitter strips the domain from hub names, which holds only where every hub shares it."""
    monkeypatch.setattr(sources, 'RUNS', Path('runs'))

    assert all(
        hub.node.endswith(criteria_tables_module.HUB_DOMAIN) for hub in sources.hub_placements()
    )


def test_the_depth_ladder_differs_in_exactly_one_variable() -> None:
    """The files of `tab:hub-depth` share the graph, the removed hub, and the seeds, and differ in depth alone."""
    payloads = [sources.run(name) for name in sources.HUB_DEPTH_SOURCES]
    for key in ('dataset', 'options', 'connector', 'seeds'):
        assert len({json.dumps(payload[key], sort_keys=True) for payload in payloads}) == 1, key
    assert len({sources._depth_label(payload) for payload in payloads}) == len(payloads)  # noqa: SLF001


def test_the_default_depth_is_named_rather_than_printed_as_null() -> None:
    """A run without `--oslom-runs` records no depth, and is labelled with OSLOM's default, 10/50.

    The flag sets `-r` and `-hr` together, so a recorded 3 means 3/3, and only its absence yields the asymmetric 10/50.
    """
    assert sources._depth_label({'oslom_runs': None}) == '10/50'  # noqa: SLF001
    assert sources._depth_label({}) == '10/50'  # noqa: SLF001
    assert sources._depth_label({'oslom_runs': 3}) == '3/3'  # noqa: SLF001
    assert sources._depth_label({'oslom_runs': 10, 'oslom_higher_runs': 50}) == '10/50'  # noqa: SLF001
    assert sources.hub_depths() == sources.HUB_DEPTH_LADDER


def test_an_unresolved_difference_has_no_direction() -> None:
    r"""A difference whose interval spans zero supports no direction claim, whatever its sign."""
    spans = sources.DepthEffect(depth='3/3', quantity='x', places=3, baseline=0.5, rule=0.51,
                                difference=0.01, low=-0.02, high=0.04)
    assert spans.direction == 0
    assert sources.DepthEffect(depth='3/3', quantity='x', places=3, baseline=0.5, rule=0.51,
                               difference=0.01, low=0.001, high=0.04).direction == 1
    assert sources.DepthEffect(depth='3/3', quantity='x', places=3, baseline=0.5, rule=0.49,
                               difference=-0.01, low=-0.04, high=-0.001).direction == -1


def test_the_hub_removal_verdict_holds_at_every_depth() -> None:
    """At twenty seeds removing the hub lowers stability at every depth, each difference resolved."""
    assert sources.depth_directions()[r'\(\Omega\)'] == {-1}
    assert sources.depth_directions()[r'Very small communities \%'] == {1}


def test_three_seeds_alone_show_the_reversal_that_twenty_do_not() -> None:
    """The twenty-seed runs' first three seeds show the three-seed reversal, an effect of seed count, not of depth.

    Seeds 42 to 44 of the twenty-seed runs also reproduce the three-seed files.
    """
    (base_3, rule_3), (base_10, rule_10) = sources.hub_first_seeds('3/3'), sources.hub_first_seeds('10/50')
    assert rule_3 > base_3
    assert rule_10 < base_10
    for name, (base, rule) in (('enron_hub_conditioning.json', (base_3, rule_3)),
                               ('enron_hub_conditioning_r10h50.json', (base_10, rule_10))):
        old = {row['arm']: row['stability_omega'] for row in sources.run(name)['hub_conditioning']}
        assert (round(base, 3), round(rule, 3)) == (old['full graph (baseline)'], old['hub removed'])


def test_no_difference_in_overlap_or_q_ov_is_resolved_at_any_depth() -> None:
    """No difference in overlap or in Q_ov is resolved at any search depth in `tab:hub-depth`."""
    effects = sources.hub_depth_effects()
    assert [e.quantity for e in effects[:len(sources.DEPTH_QUANTITIES)]] == [q for q, *_ in sources.DEPTH_QUANTITIES]
    unresolved = [e for e in effects if e.quantity in (r'Overlap \%', r'\(Q_{ov}\)')]
    assert len(unresolved) == 2 * len({e.depth for e in effects}), 'both quantities at every depth'
    assert all(e.low <= 0 <= e.high for e in unresolved), [e for e in unresolved if not e.low <= 0 <= e.high]


def test_the_depth_control_isolates_the_first_level_run_count() -> None:
    r"""The depth acts through the first-level run count, not the higher-level one.

    The 10/10 run differs from the 10/50 run in the higher-level count alone, and agrees with it on every recorded
    quantity, not only the five the table prints.
    """
    control = sources.higher_level_depth_control()

    assert control.control_depth == '10/10'
    assert control.reference_depth == '10/50'
    assert control.inert, control.differing
    assert control.seeds_identical


def test_a_partial_depth_control_cannot_pass_for_a_null(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file killed at the wall clock agrees with everything it does not contain.

    `eval_hub_conditioning.py` writes after every rule, so an unfinished run is valid JSON.
    """
    for name in (sources.HUB_DEPTH_CONTROL, sources.HUB_DEPTH_REFERENCE):
        (tmp_path / name).write_text((sources.RUNS / name).read_text())
    payload = json.loads((tmp_path / sources.HUB_DEPTH_CONTROL).read_text())
    payload['hub_conditioning'] = payload['hub_conditioning'][:1]
    payload['complete'] = False
    (tmp_path / sources.HUB_DEPTH_CONTROL).write_text(json.dumps(payload))

    monkeypatch.setattr(sources, 'RUNS', tmp_path)
    with pytest.raises(sources.MissingResultError, match='not marked complete'):
        sources.higher_level_depth_control()
