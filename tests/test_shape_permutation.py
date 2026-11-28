"""Table 10 of the criteria paper under a permutation of weight configurations within each method-graph pair."""

from __future__ import annotations

from coverchecks.report import sources


def _rows() -> dict[tuple[str, str], sources.ShapePermutation]:
    return {(row.quantity, row.instrument): row for row in sources.shape_permutations()}


def test_the_pooled_coefficients_are_the_shape_drivers_tables() -> None:
    published = {driver.quantity: driver.rho for driver in sources.shape_drivers()}
    for (quantity, instrument), row in _rows().items():
        assert row.rho == published[quantity][instrument]['pooled'][0]
        assert row.permutations == 4096  # twelve weight pairs (2 ** 12)


def test_the_debris_stability_association_does_not_hold_within_blocks() -> None:
    """The rho of 0.833 over the 24 configurations lies between methods and graphs, not within method-graph pairs."""
    row = _rows()['Very small communities \\%', 'omega']
    assert round(row.rho, 3) == 0.833
    assert row.naive_p < 0.001
    assert row.exact_p > 0.3


def test_no_q_ov_association_holds_within_the_pairs_either() -> None:
    """Over the 24 configurations no coefficient under either index passes the within-pair permutation at 0.05."""
    rows = _rows()
    assert all(row.exact_p >= 0.05 for row in rows.values())
