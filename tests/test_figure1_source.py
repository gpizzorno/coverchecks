"""The source of the criteria paper's Figure 2 carries what each of its points needs to be read."""

from __future__ import annotations

from coverchecks.report import sources


def test_every_point_carries_its_detector_its_lowest_pair_and_how_omega_was_obtained() -> None:
    for arm in sources.diagnostic_arms():
        assert arm.detector in {'OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN'}
        assert arm.omega_min is not None
        assert arm.omega is not None
        assert arm.omega_min <= arm.omega + 1e-9


def test_the_only_hollow_points_are_cddawn_on_enron_and_the_moments_ones_are_exact() -> None:
    """Only CD-DAWN's four Enron configurations have a sampled Omega, drawn hollow, and six are exact by moments.

    The six are SLPA's four Enron configurations and ego-splitting's two on the unrestricted Enron graph.
    """
    arms = sources.diagnostic_arms()
    sampled = {(a.corpus, a.detector) for a in arms if a.omega_sampled}
    assert sampled == {('Enron (internal)', 'CD-DAWN'), ('Enron (full)', 'CD-DAWN')}
    assert sum(a.omega_sampled for a in arms) == 4
    costly = {(a.corpus, a.detector) for a in arms if a.omega_by_moments}
    assert costly == {('Enron (internal)', 'SLPA'), ('Enron (full)', 'SLPA'), ('Enron (full)', 'ego-splitting')}
    assert sum(a.omega_by_moments for a in arms) == 6


def test_the_most_stable_points_are_all_cddawn() -> None:
    """CD-DAWN's six configurations lead at Omega 0.97 to 1.00, with 97 to 99.7 percent of communities very small."""
    top = sorted(sources.diagnostic_arms(), key=lambda a: a.omega, reverse=True)[:6]  # ty: ignore[no-matching-overload]
    assert {a.detector for a in top} == {'CD-DAWN'}
    assert round(min(a.omega for a in top), 2) >= 0.97
    assert all(a.debris_pct > 95 for a in top)


def test_four_significance_method_arms_exceed_half_debris_not_two() -> None:
    """On Advogato (51.96 and 54.24 percent) and the unrestricted Enron graph, both OSLOM configurations exceed half."""
    heavy = sorted((a.corpus, a.arm) for a in sources.diagnostic_arms() if a.detector == 'OSLOM' and a.debris_pct > 50)
    assert heavy == [('Advogato', 'unweighted'), ('Advogato', 'weighted'),
                     ('Enron (full)', 'unweighted'), ('Enron (full)', 'weighted')]
