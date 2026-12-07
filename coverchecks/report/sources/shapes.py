"""Module for reading the shape of a method's covers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import SHAPE_ROWS, MissingResultError, run
from coverchecks.report.sources.corpus import (
    METHOD_PRINTED,
    _interval,
    _measure,
    _sampled_omega,
)

# cover-shape thresholds, restated from :mod:`coverchecks.diagnostics`
DEBRIS_SIZE = 5
SIZE_FLOOR = 20
# the SLPA threshold reported in the shape table
SHARED_SLPA_THRESHOLD = 0.15
# result file -> the `eval_diagnostics.py --preset` that writes it
_PRESET_FOR = {
    'enron_diagnostics.json': 'enron',
    'enron_full_diagnostics.json': 'enron-full',
    'advogato_diagnostics_r3.json': 'advogato',
}
_EXTRA_FLAGS = {'advogato_diagnostics_r3.json': ' --oslom-runs 3'}
SHAPE_QUANTITIES: tuple[tuple[str, str], ...] = (
    ('Communities above the size floor per 1,000 nodes', 'substantive_per_kn'),
    ('All communities per 1,000 nodes', 'communities_per_kn'),
    ('Very small communities \\%', 'debris_pct'),
    ('Overlap \\%', 'overlap_pct'),
    ('Largest community, share of nodes', 'largest_share'),
    ('\\(Q_{ov}\\)', 'q_ov'),
)
# the two reference-free instruments, as `CoverShape` fields
SHAPE_INSTRUMENTS: dict[str, str] = {'omega': 'omega', 'q_ov': 'q_ov'}


@dataclass(frozen=True)
class CoverShape:
    """The shape of the covers returned by a method configuration on a graph with no reference cover."""

    corpus: str
    method: str
    arm: str
    k: float
    k_above_floor: float
    debris_pct: float
    median_size: float
    overlap_pct: float
    memberships_per_node: float
    # None only where neither the exact index nor an estimate is available
    # `stability_skipped` stays set where an estimate fills `omega`
    omega: float | None
    stability_skipped: str | None
    # the rest of the reference-free diagnostics, stability under the other index and three quality measures
    # none of the three quality measures may compare covers of different `k`
    onmi: float | None
    q_ov: float
    q_d: float
    q_lr: float
    # the graph's node count, and the largest community's size as a mean over seeds
    n_nodes: int
    max_size: float
    # True where `omega` was estimated by sampling node pairs rather than enumerating them
    omega_sampled: bool = False
    # True where `omega` is exact but was computed by moments
    omega_by_moments: bool = False
    # Q_dwo scored on the dataset's own weights, None on the configurations not re-run with it
    q_dwo_w: float | None = None
    # the same on unit weights, None where not recorded
    q_dwo_unit: float | None = None
    # seed-bootstrap intervals on the two stability figures, where the run recorded them
    omega_interval: tuple[float, float] | None = None
    onmi_interval: tuple[float, float] | None = None
    # the seeds used for the configuration, None where the file does not say
    n_seeds: int | None = None
    # the share of the graph's nodes the cover places in at least one community, mean over seeds
    # None where the file does not record it
    coverage_pct: float | None = None

    @property
    def substantive_per_kn(self) -> float:
        """Return the communities of at least :data:`SIZE_FLOOR` members, per thousand nodes."""
        return 1000 * self.k_above_floor / self.n_nodes

    @property
    def communities_per_kn(self) -> float:
        """Return all communities, very small ones included, per thousand nodes."""
        return 1000 * self.k / self.n_nodes

    @property
    def largest_share(self) -> float:
        """Return the share of the graph's nodes held by the largest community."""
        return self.max_size / self.n_nodes


def _onmi_max(row: dict[str, Any], source: str) -> float | None:
    """Return a row's NMI_max stability figure, and refuse the LFK column in its place.

    The column `onmi_mean` holds the LFK normalization and is never read as NMI_max.

    Arguments:
        row: one recorded diagnostic configuration.
        source: the file it came from, for the error message.

    Returns:
        The mean pairwise NMI_max across seeds, or None where stability was not computed.

    Raises:
        MissingResultError: if the row carries only the superseded LFK column.

    """
    if 'onmi_max_mean' in row:
        return float(row['onmi_max_mean'])
    if 'onmi_mean' in row:
        preset = _PRESET_FOR.get(source, f'<the preset that writes {source}>')
        msg = (
            f"{source} carries 'onmi_mean' (LFK) but not 'onmi_max_mean'. It predates the "
            'switch to NMI_max and cannot be read into a table stated by Section 3.3 to use '
            'NMI_max. Re-run the diagnostic arms that wrote it:\n'
            '  sbatch scripts/slurm/script.sbatch scripts/eval_diagnostics.py '
            f'--preset {preset}{_EXTRA_FLAGS.get(source, "")} --out runs/{source} --no-resume\n'
        )
        raise MissingResultError(msg)
    return None


def cover_shapes() -> list[CoverShape]:
    """Return every configuration's cover shape on the real correspondence networks.

    Returns:
        One entry per dataset, method, and weight configuration, in :data:`SHAPE_ROWS` order.

    Raises:
        MissingResultError: if none of the diagnostic files exist.

    """
    shapes: list[CoverShape] = []
    for (name, graph), corpus in SHAPE_ROWS.items():
        if not (core.RUNS / name).exists():
            continue
        sampled = _sampled_omega(name)
        for row in run(name):
            if row['graph'] != graph:
                continue
            if row['method'] == 'slpa' and row['threshold'] != SHARED_SLPA_THRESHOLD:
                continue
            estimate = sampled.get((row['method'], row['arm']))
            exact = row.get('omega_mean') is not None
            shapes.append(
                CoverShape(
                    corpus=corpus,
                    method=METHOD_PRINTED.get(row['method'], row['method'].upper()),
                    arm=row['arm'],
                    k=float(row['k']),
                    k_above_floor=float(row['k_above_floor']),
                    debris_pct=float(row['debris_pct']),
                    median_size=float(row['median_size']),
                    overlap_pct=float(row['overlap_pct']),
                    memberships_per_node=float(row['memberships_per_node']),
                    omega=(float(row['omega_mean']) if exact else None if estimate is None else estimate['omega']),
                    omega_sampled=not exact and estimate is not None,
                    omega_by_moments=row.get('omega_method') == 'moments',
                    stability_skipped=row.get('stability_skipped'),
                    onmi=_onmi_max(row, name),
                    q_ov=_measure(row, 'ov_modularity'),
                    q_d=_measure(row, 'dq_modularity'),
                    q_lr=_measure(row, 'lq_modularity'),
                    n_nodes=int(row['n_nodes']),
                    max_size=float(row['max_size']),
                    q_dwo_w=(_measure(row, 'dwo_modularity_w') if 'dwo_modularity_w' in row else None),
                    q_dwo_unit=(_measure(row, 'dwo_modularity') if 'dwo_modularity' in row else None),
                    omega_interval=_interval(row, 'omega', None if exact else estimate),
                    onmi_interval=_interval(row, 'onmi_max'),
                    n_seeds=int(row['n_seeds']) if row.get('n_seeds') is not None else None,
                    coverage_pct=float(row['coverage_pct']) if row.get('coverage_pct') is not None else None,
                ),
            )
    if not shapes:
        listed = ', '.join(sorted({name for name, _ in SHAPE_ROWS}))
        msg = f'no diagnostic results found. Expected one of {listed} under {core.RUNS}/'
        raise MissingResultError(msg)
    for (name, graph), corpus in SHAPE_ROWS.items():
        if (core.RUNS / name).exists() and not any(s.corpus == corpus for s in shapes):
            msg = (
                f'{name} exists but holds no row with graph == {graph!r}, so {corpus} would '
                f'be missing from the table rather than reported as absent. Check the graph '
                f'label recorded by the producer.'
            )
            raise MissingResultError(msg)
    corpora_order = list(dict.fromkeys(SHAPE_ROWS.values()))
    return sorted(
        shapes,
        key=lambda s: (corpora_order.index(s.corpus), s.method, s.arm != 'unweighted'),
    )


@dataclass(frozen=True)
class ShapeDriver:
    """The rank correlation of a cover-shape quantity with each instrument, pooled and within each method."""

    quantity: str
    # instrument -> slice ('pooled' or a method) -> (Spearman rho, two-sided p, n)
    rho: dict[str, dict[str, tuple[float, float, int]]]


def shape_drivers() -> list[ShapeDriver]:
    """Rank-correlate each shape quantity with stability and with Q_ov, across the configurations.

    The coefficients are descriptive, since the configurations are not a sample,
    and the p-values only mark the coefficients that would pass a test.

    Returns:
        One :class:`ShapeDriver` per :data:`SHAPE_QUANTITIES` entry.

    Raises:
        MissingResultError: if any configuration lacks a stability figure.

    """
    from scipy.stats import spearmanr  # noqa: PLC0415

    shapes = cover_shapes()
    if any(s.omega is None for s in shapes):
        msg = 'an arm has no stability figure, so the shape correlations would silently drop it'
        raise MissingResultError(msg)
    slices = {
        'pooled': shapes,
        **{m: [s for s in shapes if s.method == m] for m in ('OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN')},
    }
    drivers = []
    for label, attribute in SHAPE_QUANTITIES:
        rho: dict[str, dict[str, tuple[float, float, int]]] = {}
        for instrument, field in SHAPE_INSTRUMENTS.items():
            if field == attribute:
                continue
            rho[instrument] = {}
            for name, arms in slices.items():
                result = spearmanr([getattr(s, field) for s in arms], [getattr(s, attribute) for s in arms])
                rho[instrument][name] = (float(result.statistic), float(result.pvalue), len(arms))
        drivers.append(ShapeDriver(quantity=label, rho=rho))
    return drivers


@dataclass(frozen=True)
class ShapePermutation:
    """A coefficient of the criteria paper's Table 10, with its naive p and an exact within-block permutation p."""

    quantity: str
    instrument: str
    rho: float
    naive_p: float
    # the share of the 2^blocks swaps of the weight configurations within each graph x method block whose |rho| is at
    # least the observed one
    exact_p: float
    permutations: int


def shape_permutations() -> list[ShapePermutation]:
    """Test the pooled coefficients of the criteria paper's Table 10 by swapping configurations within blocks.

    A block is one graph and method, and its two weight configurations stay together. With b blocks there are 2^b
    permutations, so p cannot fall below 2^-b.
    """
    import itertools  # noqa: PLC0415

    from scipy.stats import spearmanr  # noqa: PLC0415

    shapes = cover_shapes()
    blocks: dict[tuple[str, str], list[CoverShape]] = defaultdict(list)
    for shape in shapes:
        blocks[shape.corpus, shape.method].append(shape)
    keys = list(blocks)
    rows = []
    for label, attribute in SHAPE_QUANTITIES:
        for instrument, field in SHAPE_INSTRUMENTS.items():
            if field == attribute:
                continue
            x = [getattr(s, attribute) for key in keys for s in blocks[key]]
            observed = spearmanr(x, [getattr(s, field) for key in keys for s in blocks[key]])
            extreme = total = 0
            for flips in itertools.product((False, True), repeat=len(keys)):
                y = [
                    value
                    for key, flip in zip(keys, flips, strict=True)
                    for value in (
                        [getattr(s, field) for s in blocks[key]][::-1]
                        if flip
                        else [getattr(s, field) for s in blocks[key]]
                    )
                ]
                total += 1
                extreme += abs(float(spearmanr(x, y)[0])) >= abs(float(observed[0])) - 1e-12
            rows.append(
                ShapePermutation(
                    quantity=label,
                    instrument=instrument,
                    rho=float(observed[0]),
                    naive_p=float(observed[1]),
                    exact_p=extreme / total,
                    permutations=total,
                )
            )
    return rows
