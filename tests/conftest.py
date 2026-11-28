"""Shared fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def sampling_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the binomial moments unaffordable, so that a test above the budget exercises the sampling fallback.

    Omega above the enumeration budget is computed exactly by moments, and sampled only where the moments are
    unaffordable (`coverchecks.diagnostics.MOMENTS_COST_LIMIT`).
    """
    import coverchecks.diagnostics  # noqa: PLC0415
    import coverchecks.scoring  # noqa: PLC0415

    monkeypatch.setattr(coverchecks.diagnostics, 'MOMENTS_COST_LIMIT', 0)
    monkeypatch.setattr(coverchecks.scoring, 'MOMENTS_COST_LIMIT', 0)
