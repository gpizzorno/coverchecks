"""Module for applying Holm's correction to the families of tests."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

from coverchecks.report.sources.collapse_rules import COLLAPSE_SCALE_METHODS, collapse_at_scale
from coverchecks.report.sources.comparison import (
    SUBSETS,
    compare_by_mu,
    compare_subsets,
    projection_pairs,
)
from coverchecks.report.sources.core import (
    BASELINE,
    CAP_SUITES,
    COMPARISON_SUITES,
    PROJECTION_SUITES,
    SCALE_SUITES,
    SECOND_BASELINES,
    SELECTION_PROTOCOLS,
    SPARSE_SUITES,
)
from coverchecks.report.sources.methods import COMPARISON_METHODS

HOLM_BANDS: dict[str, tuple[str, ...]] = {
    '1,000 nodes': (*COMPARISON_SUITES, *CAP_SUITES, *SPARSE_SUITES),
    'larger sizes': tuple(SCALE_SUITES),
}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm's step-down adjusted p-values, in the order given.

    The i-th smallest of the m p-values, counting from zero, is multiplied by m - i,
    and the sequence is then made monotone.
    """
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


@dataclass(frozen=True)
class FamilyTest:
    """A paired test, its family, and its p-value before and after Holm's correction within the family."""

    family: str
    key: tuple[str, ...]
    margin: float
    p_value: float
    p_holm: float


def _family(name: str, tests: Sequence[tuple[tuple[str, ...], float, float]]) -> dict[tuple[str, ...], FamilyTest]:
    adjusted = holm_adjust([p for _, _, p in tests])
    return {
        key: FamilyTest(name, key, margin, p, corrected)
        for (key, margin, p), corrected in zip(tests, adjusted, strict=True)
    }


def _overlapping_methods() -> tuple[str, ...]:
    return tuple(m for m in COMPARISON_METHODS if m != BASELINE)


@functools.cache
def versus_family(
    against: str = BASELINE,
    band: str = '1,000 nodes',
    protocol: str = 'oracle',
    subset: str = SUBSETS[-1][0],
    index: str = 'omega',
) -> dict[tuple[str, ...], FamilyTest]:
    """Test every overlapping method against one partitioning method on every suite of one size.

    The tests are made on one subset under one protocol, and are keyed by (method, suite). Under an `index` other
    than Omega, the covers are still those selected by Omega.
    """
    keep = [pair for pair in SUBSETS if pair[0] == subset]
    tests = []
    for suite in HOLM_BANDS[band]:
        for method in _overlapping_methods():
            [row] = compare_subsets(method, index=index, suite=suite, protocol=protocol, against=against, subsets=keep)
            tests.append(((method, suite), row.margin, row.p_value))
    return _family(
        f'against {against}, {band}, {protocol}, {subset}' + ('' if index == 'omega' else f', {index}'), tests
    )


@functools.cache
def control_family(subset: str = SUBSETS[-1][0]) -> dict[tuple[str, ...], FamilyTest]:
    """Test each control against the baseline on one subset, on every planted suite at every size."""
    keep = [pair for pair in SUBSETS if pair[0] == subset]
    tests = []
    for band in HOLM_BANDS.values():
        for suite in band:
            for control in SECOND_BASELINES:
                [row] = compare_subsets(control, suite=suite, subsets=keep)
                tests.append(((control, suite), row.margin, row.p_value))
    return _family(f'the controls against {BASELINE}, {subset}', tests)


@functools.cache
def mixing_family(suite: str = 'lfr-om2') -> dict[tuple[str, ...], FamilyTest]:
    """Test every overlapping method against the baseline at each mixing value of one suite."""
    tests = [
        ((method, f'{mu:g}'), row.margin, row.p_value)
        for method in _overlapping_methods()
        for mu, row in compare_by_mu(method, suite).items()
    ]
    return _family(f'against {BASELINE} by mixing value, {suite}', tests)


@functools.cache
def projection_family(protocol: str = 'oracle') -> dict[tuple[str, ...], FamilyTest]:
    """Test every method on the directed graphs against their projection, on the overlap subset."""
    tests = [((row.method,), row.difference, row.p_value) for row in projection_pairs(SUBSETS[-1][0], protocol)]
    return _family(f'the directed graphs against their projection, {protocol}', tests)


@functools.cache
def projected_family(protocol: str = 'oracle') -> dict[tuple[str, ...], FamilyTest]:
    """Test every overlapping method against the baseline on the projection's overlap subset."""
    [projected] = PROJECTION_SUITES
    keep = [SUBSETS[-1]]
    tests = []
    for method in _overlapping_methods():
        [row] = compare_subsets(method, suite=projected, protocol=protocol, subsets=keep)
        tests.append(((method,), row.margin, row.p_value))
    return _family(f'against {BASELINE} on the projection, {protocol}', tests)


@functools.cache
def leaders_family() -> dict[tuple[str, ...], FamilyTest]:
    """Test OSLOM against ego-splitting at the larger sizes."""
    last, whole = SUBSETS[-1], SUBSETS[0]
    specs = [(suite, last, protocol) for suite in SCALE_SUITES for protocol in ('oracle', 'heldout_graph')]
    specs.append((list(SCALE_SUITES)[-1], whole, 'oracle'))
    tests = []
    for suite, subset, protocol in specs:
        [row] = compare_subsets('OSLOM', suite=suite, protocol=protocol, against='ego-splitting', subsets=[subset])
        tests.append(((suite, subset[0], protocol), row.margin, row.p_value))
    return _family('OSLOM against ego-splitting, larger sizes', tests)


@functools.cache
def collapse_family() -> dict[tuple[str, ...], FamilyTest]:
    """Test the collapsed covers of the three leading methods against the baseline at the larger sizes."""
    tests = []
    for suite in SCALE_SUITES:
        for method in COLLAPSE_SCALE_METHODS:
            cell = collapse_at_scale(method, suite)
            tests.append(((method, suite), cell.collapsed_margin, cell.collapsed_p))
    return _family(f'collapsed covers against {BASELINE}, larger sizes', tests)


def test_families() -> dict[str, dict[tuple[str, ...], FamilyTest]]:
    """Return every family of tests, by name."""
    families: list[dict[tuple[str, ...], FamilyTest]] = []
    for band in HOLM_BANDS:
        protocols = SELECTION_PROTOCOLS if band == '1,000 nodes' else ('oracle', 'heldout_graph')
        for protocol in (p for p in protocols if p != 'heldout_mu'):
            families += [
                versus_family(BASELINE, band, protocol, subset) for subset, _ in SUBSETS if 'band' not in subset
            ]
        families += [versus_family(control, band) for control in SECOND_BASELINES]
    families += [control_family(subset) for subset, _ in SUBSETS if 'band' not in subset]
    families += [mixing_family('lfr-om2'), mixing_family('sbm')]
    for protocol in (p for p in SELECTION_PROTOCOLS if p != 'heldout_mu'):
        families += [projection_family(protocol), projected_family(protocol)]
    families += [leaders_family(), collapse_family()]
    return {next(iter(family.values())).family: family for family in families}


def holm_reversals(level: float = 0.05) -> list[FamilyTest]:
    """Return the tests significant at `level` before Holm's correction within their family and not after it."""
    return [
        test for family in test_families().values() for test in family.values() if test.p_value < level <= test.p_holm
    ]
