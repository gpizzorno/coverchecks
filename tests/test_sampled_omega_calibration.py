"""The sampled Omega estimator against the exact index on real covers."""

from __future__ import annotations

from coverchecks.report import sources


def test_the_estimator_is_unbiased() -> None:
    calibration = sources.sampled_omega_calibration()
    assert abs(calibration.z_mean) < 0.2


def test_its_interval_is_somewhat_too_narrow() -> None:
    """Of 120 intervals, 108 cover the exact value, and the spread is about 15 percent above the stated one."""
    calibration = sources.sampled_omega_calibration()
    assert (calibration.pairs, calibration.intervals, calibration.covered) == (12, 120, 108)
    assert 1.1 < calibration.z_sd < 1.2


def test_the_sampling_error_is_larger_than_stated_on_these_covers() -> None:
    """At two million pairs the sampling error on the OSLOM covers reaches 0.006, well above 0.001."""
    assert sources.sampled_omega_calibration().largest_sd > 0.005


