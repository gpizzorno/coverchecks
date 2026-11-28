"""Tests for the cost of each method on the timing ladder (comparison paper, Section 8)."""

from __future__ import annotations

from coverchecks.report import sources


def test_the_cost_ladder_is_rectangular() -> None:
    """Every method is timed at every size with the same seed count, so each exponent is fitted over the same range."""
    measured = sources.timings()
    assert len({entry.sizes for entry in measured}) == 1
    assert len({entry.seeds for entry in measured}) == 1
    assert all(entry.timed_out == 0 for entry in measured)
    assert all(len(entry.seconds) == len(entry.sizes) for entry in measured)


def test_oslom_has_the_steepest_cost_exponent_and_coda_the_lowest() -> None:
    """OSLOM's cost exponent is the steepest of the seven, and CoDA's the lowest."""
    measured = {entry.method: entry for entry in sources.timings()}
    steepest = max(measured.values(), key=lambda t: t.exponent)
    assert steepest.method == 'OSLOM'
    lowest = min((t for t in measured.values() if t.method != steepest.method), key=lambda t: t.exponent)
    assert lowest.method == 'CoDA'
    # every fit but CoDA's has an R^2 above 0.99, and CoDA's runtime is nearly flat to 5,000 nodes
    assert all(entry.r_squared > 0.99 for entry in measured.values() if entry.method != 'CoDA')


def test_oslom_takes_about_two_hundred_times_slpa_s_time_at_the_top_size() -> None:
    """At the top size, OSLOM takes roughly 200 times SLPA's time."""
    measured = {entry.method: entry for entry in sources.timings()}
    ratio = measured['OSLOM'].seconds[-1] / measured['SLPA'].seconds[-1]
    assert 195 < ratio < 205, ratio


def test_the_timing_ladder_ran_under_two_ceilings_and_reached_neither() -> None:
    """The timing ladder ran under two ceilings, and three entries ran past an hour under the larger.

    No entry timed out, so none is a bound.
    """
    rows = sources.run('timing.json')
    ceilings = sorted({row['timeout'] for row in rows})
    assert len(ceilings) == 2, 'the footnote describes exactly two ceilings'
    assert not any(row['timed_out'] for row in rows), 'a timed-out cell would be a bound'

    lower = [row['seconds'] for row in rows if row['timeout'] == ceilings[0]]
    upper = [row['seconds'] for row in rows if row['timeout'] == ceilings[1]]
    assert len(lower) == 87
    assert len(upper) == 3
    assert round(max(lower) / 60) == 16
    assert round(min(upper) / 60) == 68
    assert round(max(upper) / 60) == 76
