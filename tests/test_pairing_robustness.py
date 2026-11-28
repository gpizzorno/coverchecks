"""The pairing demonstration's 12 resolved settings under correction and replication (criteria paper, Section 6.1).

Paired intervals clear zero at 12 of 120 settings against none unpaired, and the tests show that the 12 are not
evidence of real effects.
"""

from __future__ import annotations

from coverchecks.report import sources


def test_the_published_counts_are_unchanged() -> None:
    gain = sources.pairing_gain()
    assert (gain.resolved_paired, gain.resolved_unpaired, gain.settings) == (12, 0, 120)
    assert (round(gain.paired_ci, 3), round(gain.unpaired_ci, 3)) == (0.027, 0.229)


def test_no_resolved_setting_survives_a_multiple_comparison_correction() -> None:
    check = sources.pairing_robustness()
    assert (check.holm, check.benjamini_hochberg) == (0, 0)
    assert check.expected_by_chance == 6.0
    assert round(check.min_p, 4) == 0.0175


def test_the_twelve_do_not_survive_holding_out_most_subsamples() -> None:
    held_out = sources.pairing_robustness().held_out
    assert sorted(held_out.values()) == [0, 1, 2, 2, 11]


def test_against_the_categories_the_sign_reverses_on_all_twelve() -> None:
    metrics = sources.pairing_robustness().metrics
    for accuracy in ('gt_omega_mean', 'gt_onmi_mean'):
        assert metrics[accuracy]['same_sign_of_these'] == 0, accuracy
    assert metrics['lq_modularity_mean']['resolved_of_these'] == 12
