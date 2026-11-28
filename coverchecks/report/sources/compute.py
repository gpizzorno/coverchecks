"""Module for reading the compute that the scheduler recorded for the cluster jobs."""

from __future__ import annotations

from dataclasses import dataclass

from coverchecks.report.sources.core import run

# job names the accounting table may carry
COMPUTE_JOB_NAMES = frozenset(
    {'mltc-sweep', 'mltc-queue', 'mltc-script', 'mltc-tar-covers', 'interactive', 'enron-diag', 'enron-diag-full'}
)


@dataclass(frozen=True)
class ComputeTotal:
    """The compute that the scheduler recorded for the cluster jobs."""

    core_hours: float
    allocations: int
    coverage_complete: bool
    by_name: dict[str, float]
    by_state: dict[str, float]


def compute_total() -> ComputeTotal:
    """Return the recorded compute total.

    Raises:
        ValueError: if the accounting table carries a job name that is not this project's.

    """
    data = run('compute_total.json')
    # the CoDA pilot's jobs (coda-ho-*, coda-fixed-*, and coda-build) are this project's too
    foreign = {name for name in data['core_hours_by_name'] if not name.startswith('coda-')} - COMPUTE_JOB_NAMES
    if foreign:
        msg = f'job names outside this project in the accounting table: {sorted(foreign)}'
        raise ValueError(msg)
    return ComputeTotal(
        core_hours=float(data['core_hours_total']),
        allocations=int(data['jobs']),
        coverage_complete=bool(data['coverage_complete']),
        by_name={k: float(v) for k, v in data['core_hours_by_name'].items()},
        by_state={k: float(v) for k, v in data['core_hours_by_state'].items()},
    )
