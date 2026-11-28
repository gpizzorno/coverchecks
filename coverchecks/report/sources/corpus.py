"""Module for reading the datasets."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import (
    DBLP_DIR,
    DBLP_SUITE,
    SHAPE_ROWS,
    MissingResultError,
    _gzipped_json,
    run,
)

# mapping from the method key in a diagnostics row to its printed representation
METHOD_PRINTED: dict[str, str] = {
    'oslom': 'OSLOM',
    'slpa': 'SLPA',
    'ego_splitting': 'ego-splitting',
    'cd_dawn': 'CD-DAWN',
    'cpmd': 'CPMd',
    'link_communities': 'link communities',
    'coda': 'CoDA',
}
# result files holding reference-free diagnostic configurations
DIAGNOSTIC_ARMS: dict[str, str] = {
    'c3_advogato.json': 'Advogato',
    'c3_enron.json': 'Enron (internal)',
    'c3_enron_full.json': 'Enron (full)',
    **{
        f'c19/{stem}_{short}_{arm}.json': corpus
        for stem, corpus in (('advogato', 'Advogato'), ('enron', 'Enron (internal)'), ('enron_full', 'Enron (full)'))
        for short in ('egosplit', 'cddawn')
        for arm in ('unweighted', 'weighted')
    },
}
# how a dataset is printed where that differs from its key
PRINTED_NAMES: dict[str, str] = {
    'Enron (internal)': 'Enron, internal',
    'Enron (unrestricted)': 'Enron, unrestricted',
    'Enron (full)': 'Enron, unrestricted',
    'LFR mu=0.3': r'LFR, \(\mu = 0.3\)',
    'LFR mu=0.5': r'LFR, \(\mu = 0.5\)',
    'LFR mu=0.6': r'LFR, \(\mu = 0.6\)',
}
# runs that estimate Omega by sampling
SAMPLED_OMEGA: dict[str, str] = {
    'enron_diagnostics.json': 'enron_diagnostics_sampled.json',
    'enron_full_diagnostics.json': 'enron_full_diagnostics_sampled.json',
}


@dataclass(frozen=True)
class Corpus:
    """A row of the datasets table."""

    name: str
    graphs: int  # how many graphs the family holds, 1 for a single dataset
    nodes: int  # median across the family
    edges: int  # median across the family
    directed: bool
    weighted: bool
    truth: str  # what the reference cover is, or why there is none
    role: str  # what the criteria paper uses it for
    # how many realizations of a planted family were generated, with `graphs` counting one
    realisations: int = 1


def _median_exact(values: list[int]) -> int | float:
    """Return the median of a non-empty list of counts."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    total = ordered[middle - 1] + ordered[middle]
    return total // 2 if total % 2 == 0 else total / 2


def _median(values: list[int]) -> int:
    """Return the median, rounded to an integer, of a non-empty list."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return round((ordered[middle - 1] + ordered[middle]) / 2)


def _index(path: Path) -> list[dict[str, Any]]:
    """Read a benchmark index file written by the build scripts."""
    if not path.exists():
        msg = (
            f'{path} not found; restore the planted suites from the deposit, or generate them with '
            'scripts/build_lfr.py and scripts/build_sbm.py'
        )
        raise MissingResultError(msg)
    return json.loads(path.read_text())


class _Family(list[dict[str, Any]]):
    """The graphs of a suite's first realization, with every realization's graphs beside them in `every`."""

    every: list[dict[str, Any]]


def _suite_family(directory: Path, names: Sequence[str]) -> tuple[_Family, int]:
    """Read one or more suite indexes in every realization, and count the realizations generated of each.

    A family whose indexes were built in different numbers of realizations is refused.
    """
    graphs = _Family(graph for name in names for graph in _index(directory / name))
    replicates = {name: sorted(directory.glob(f'r0[1-9]_{name}')) for name in names}
    counts = {1 + len(paths) for paths in replicates.values()}
    if len(counts) != 1:
        msg = f'{names} were built in different numbers of realisations: {sorted(counts)}'
        raise ValueError(msg)
    graphs.every = [*graphs, *(graph for name in names for path in replicates[name] for graph in _index(path))]
    [realisations] = counts
    if len(graphs.every) != len(graphs) * realisations:
        msg = f'{names}: {len(graphs.every)} graphs in {realisations} realisations of {len(graphs)}'
        raise ValueError(msg)
    return graphs, realisations


def _planted(name: str, graphs: _Family, realisations: int, *, weighted: bool, role: str) -> Corpus:
    return Corpus(
        name=name,
        graphs=len(graphs),
        nodes=_median([g['n_nodes'] for g in graphs.every]),
        edges=_median([g['n_edges'] for g in graphs.every]),
        directed=True,
        weighted=weighted,
        truth='planted cover',
        role=role,
        realisations=realisations,
    )


def measure_corpora(data_dir: Path = core.DATA) -> list[Corpus]:
    """Measure every dataset from the files on disk.

    Arguments:
        data_dir: root of the datasets.

    Returns:
        One row per dataset family, synthetic first, then derived, then real.

    Raises:
        MissingResultError: if a dataset has not been built or downloaded.

    """
    lfr_dir = data_dir / 'lfr-benchmarks'
    lfr, lfr_realisations = _suite_family(lfr_dir, ('index.json',))
    # the same family at 10,000 and 50,000 nodes
    lfr10k, lfr10k_realisations = _suite_family(data_dir / 'lfr-large', ('lfr10k_index.json',))
    # the two-membership suite at a requested mean degree of five
    sparse, sparse_realisations = _suite_family(lfr_dir, ('deg5_index.json',))
    lfr50k, lfr50k_realisations = _suite_family(data_dir / 'lfr-large', ('lfr50k_index.json',))
    om3, om3_realisations = _suite_family(lfr_dir, ('om3_index.json',))
    # four and five memberships
    om4, om4_realisations = _suite_family(lfr_dir, ('om4_index.json',))
    om5, om5_realisations = _suite_family(lfr_dir, ('om5_index.json',))
    # the three further weighted suites: the contrast map, the weights-only suite,
    # and weights drawn from the two real networks
    contrast, contrast_realisations = _suite_family(
        lfr_dir, tuple(f'wmu{w}_index.json' for w in ('05', '10', '20', '30', '40', '50', '60'))
    )
    weights_only, weights_only_realisations = _suite_family(
        lfr_dir, tuple(sorted(path.name for path in lfr_dir.glob('wo_*_index.json')))
    )
    samples, samples_realisations = _suite_family(
        lfr_dir,
        tuple(
            sorted(path.name for pattern in ('wenr*_index.json', 'wadv*_index.json') for path in lfr_dir.glob(pattern))
        ),
    )
    # the weighted suite, on a narrower mu grid with `weight_mu` held at 0.3
    wlfr, wlfr_realisations = _suite_family(lfr_dir, ('windex.json',))
    # `sbm_index.json`
    sbm, sbm_realisations = _suite_family(data_dir / 'sbm-benchmarks', ('sbm_index.json',))
    wtc_five = _index(data_dir / 'wiki-topcats-subsamples' / 'index.json')
    wtc = [*wtc_five, *_index(data_dir / 'wiki-topcats-subsamples' / 'ext_index.json')]

    # the ten distinct subsamples, not `dblp-subsamples`
    dblp_paths = sorted((data_dir / DBLP_DIR).glob(DBLP_SUITE))
    if not dblp_paths:
        msg = (
            f'no DBLP subsamples matching {DBLP_SUITE} in {data_dir / DBLP_DIR}; '
            'run python scripts/build_dblp.py --n 10 --max-communities 60 --out data/dblp-k60x10d'
        )
        raise MissingResultError(msg)
    dblp = [_gzipped_json(p)['stats'] for p in dblp_paths]

    # the real graphs have no stored index, so their sizes come from the loader
    from coverchecks.datasets import load_dataset  # noqa: PLC0415

    enron = load_dataset('enron', data_dir, {'internal_only': True, 'min_weight': 1})
    # the unrestricted graph, external tail included, as the `enron-full` preset loads it
    enron_full = load_dataset('enron', data_dir, {'internal_only': False, 'min_weight': 1})
    advogato = load_dataset('advogato', data_dir, {})
    eu_core = load_dataset('email-eu-core', data_dir, {})

    return [
        Corpus(
            name='LFR planted-overlap',
            graphs=len(lfr),
            nodes=_median([g['n_nodes'] for g in lfr.every]),
            edges=_median([g['n_edges'] for g in lfr.every]),
            directed=True,
            weighted=False,
            truth='planted cover',
            role=r'\S\ref{sec:peak}, \S\ref{sec:comparison}',
            realisations=lfr_realisations,
        ),
        # the same generator, grid, and community sizes at ten and 50 times the size, the larger on mu <= 0.6
        _planted(
            'LFR planted-overlap, 10,000 nodes', lfr10k, lfr10k_realisations, weighted=False, role=r'\S\ref{sec:peak}'
        ),
        _planted(
            'LFR planted-overlap, 50,000 nodes', lfr50k, lfr50k_realisations, weighted=False, role=r'\S\ref{sec:peak}'
        ),
        # the same generator and grid, with three memberships per overlapping node
        _planted(
            'LFR planted-overlap, three memberships',
            om3,
            om3_realisations,
            weighted=False,
            role=r'\S\ref{sec:stability}, \S\ref{sec:generalisation}',
        ),
        _planted(
            'LFR planted-overlap, four memberships',
            om4,
            om4_realisations,
            weighted=False,
            role=r'\S\ref{sec:generalisation}',
        ),
        _planted(
            'LFR planted-overlap, five memberships',
            om5,
            om5_realisations,
            weighted=False,
            role=r'\S\ref{sec:generalisation}',
        ),
        _planted(
            'LFR planted-overlap, sparse', sparse, sparse_realisations, weighted=False, role=r'\S\ref{sec:comparison}'
        ),
        Corpus(
            # planted weights and a narrower mu grid, [0.3, 0.6]
            name='LFR weighted planted-overlap',
            graphs=len(wlfr),
            nodes=_median([g['n_nodes'] for g in wlfr.every]),
            edges=_median([g['n_edges'] for g in wlfr.every]),
            directed=True,
            weighted=True,
            truth='planted cover',
            role=r'\S\ref{sec:methods}, \S\ref{sec:weights}',
            realisations=wlfr_realisations,
        ),
        _planted(
            'LFR weighted, varied contrast', contrast, contrast_realisations, weighted=True, role=r'\S\ref{sec:weights}'
        ),
        _planted(
            'LFR weighted, weights only',
            weights_only,
            weights_only_realisations,
            weighted=True,
            role=r'\S\ref{sec:weights}',
        ),
        _planted(
            'LFR weighted, real weight samples',
            samples,
            samples_realisations,
            weighted=True,
            role=r'\S\ref{sec:weights}',
        ),
        Corpus(
            name='SBM planted-overlap',
            graphs=len(sbm),
            nodes=_median([g['n_nodes'] for g in sbm.every]),
            edges=_median([g['n_edges'] for g in sbm.every]),
            directed=True,
            weighted=False,
            truth='planted cover',
            role=r'\S\ref{sec:generalisation}',
            realisations=sbm_realisations,
        ),
        Corpus(
            name='DBLP co-authorship',
            graphs=len(dblp),
            nodes=_median([g['n_nodes'] for g in dblp]),
            edges=_median([g['n_edges'] for g in dblp]),
            directed=False,
            weighted=False,
            truth='publication venues',
            role=r'\S\ref{sec:peak}',
        ),
        Corpus(
            name='wiki-topcats',
            graphs=len(wtc),
            nodes=_median([g['n_nodes'] for g in wtc]),
            edges=_median([g['n_edges'] for g in wtc]),
            directed=True,
            weighted=False,
            truth='editorial categories',
            role=r'\S\ref{sec:transfer}',
        ),
        Corpus(
            name='wiki-topcats, first five',
            graphs=len(wtc_five),
            nodes=_median([g['n_nodes'] for g in wtc_five]),
            edges=_median([g['n_edges'] for g in wtc_five]),
            directed=True,
            weighted=False,
            truth='editorial categories',
            role=r'\S\ref{sec:matched}',
        ),
        Corpus(
            # the departments are a partition, so this dataset scores community recovery, not overlap detection
            name='email-Eu-core',
            graphs=1,
            nodes=eu_core.number_of_nodes(),
            edges=eu_core.number_of_edges(),
            directed=True,
            weighted=False,
            truth='departments (partition)',
            role=r'\S\ref{sec:transfer}',
        ),
        Corpus(
            name='Advogato',
            graphs=1,
            nodes=advogato.number_of_nodes(),
            edges=advogato.number_of_edges(),
            directed=True,
            # trust levels, on three values
            weighted=True,
            truth='none',
            role=r'\S\ref{sec:stability}, \S\ref{sec:transfer}, \S\ref{sec:weights}',
        ),
        Corpus(
            name='Enron (internal)',
            graphs=1,
            nodes=enron.number_of_nodes(),
            edges=enron.number_of_edges(),
            directed=True,
            weighted=True,
            # the custodian titles are ranks, not communities
            truth='none (titles are ranks)',
            role=r'\S\ref{sec:stability}, \S\ref{sec:transfer}, \S\ref{sec:weights}',
        ),
        Corpus(
            name='Enron (unrestricted)',
            graphs=1,
            nodes=enron_full.number_of_nodes(),
            edges=enron_full.number_of_edges(),
            directed=True,
            weighted=True,
            truth='none (titles are ranks)',
            role=r'\S\ref{sec:stability}, \S\ref{sec:battery}',
        ),
    ]


@dataclass(frozen=True)
class Arm:
    """A method configuration measured without a reference cover, for the stability panel."""

    corpus: str
    method: str
    arm: str
    omega: float | None
    onmi_max: float
    debris_pct: float
    k: float
    overlap_pct: float
    omega_sampled: bool = False
    omega_by_moments: bool = False
    omega_half_width: float | None = None
    omega_min: float | None = None
    onmi_max_min: float | None = None
    omega_interval: tuple[float, float] | None = None
    onmi_max_interval: tuple[float, float] | None = None

    @property
    def detector(self) -> str:
        """Return the method's name."""
        return METHOD_PRINTED.get(self.method, self.method)


def printed_name(corpus: str) -> str:
    """Return the name a table or figure prints for a dataset key."""
    return PRINTED_NAMES.get(corpus, corpus)


def _sampled_omega(name: str) -> dict[tuple[str, str], dict[str, float | None]]:
    """Return the sampled Omega estimates for one diagnostic file, keyed by ``(method, arm)``.

    They are read from the supplement :data:`SAMPLED_OMEGA` names, or from the rows themselves where they carry
    the estimate inline.
    """
    supplement = SAMPLED_OMEGA.get(name)
    rows = run(supplement) if supplement is not None and (core.RUNS / supplement).exists() else run(name)
    return {
        (row['method'], row['arm']): {
            'omega': float(row['omega_sampled_mean']),
            'half_width': float(row['omega_sampled_min']) - float(row['omega_sampled_low']),
            'min': float(row['omega_sampled_min']),
            'low': (float(row['omega_sampled_boot_low']) if row.get('omega_sampled_boot_low') is not None else None),
            'high': (float(row['omega_sampled_boot_high']) if row.get('omega_sampled_boot_high') is not None else None),
        }
        for row in rows
        if row.get('omega_sampled_mean') is not None
    }


def _interval(row: dict[str, Any], index: str, estimate: dict[str, Any] | None = None) -> tuple[float, float] | None:
    """Return a configuration's seed-bootstrap interval on one agreement index, None where the run recorded none."""
    if index == 'omega' and estimate is not None:
        return None if estimate.get('low') is None else (estimate['low'], estimate['high'])
    low, high = row.get(f'{index}_boot_low'), row.get(f'{index}_boot_high')
    return None if low is None or high is None else (float(low), float(high))


def _measure(row: dict[str, Any], column: str) -> float:
    """Return a measure's mean over seeds where every seed was scored, and otherwise the first seed's value."""
    return float(row[f'{column}_mean'] if f'{column}_mean' in row else row[column])


def diagnostic_arms() -> list[Arm]:
    """Collect every measured configuration that carries both a stability figure and a share of very small communities.

    Returns:
        One entry per configuration, across every diagnostic result present.

    Raises:
        MissingResultError: if none of the diagnostic files exist.

    """
    arms: list[Arm] = []
    for name, corpus in DIAGNOSTIC_ARMS.items():
        if not (core.RUNS / name).exists():
            continue
        sampled = _sampled_omega(name)
        for row in run(name):
            # keyed on NMI_max, not Omega, so that the configurations Omega cannot afford to score are kept
            if row.get('onmi_max_mean') is None or row.get('debris_pct') is None:
                continue
            omega = row.get('omega_mean')
            estimate = None if omega is not None else sampled.get((row['method'], row['arm']))
            arms.append(
                Arm(
                    corpus=corpus,
                    method=row['method'],
                    arm=row['arm'],
                    omega=(float(omega) if omega is not None else None if estimate is None else estimate['omega']),
                    omega_sampled=estimate is not None,
                    omega_by_moments=row.get('omega_method') == 'moments',
                    omega_half_width=None if estimate is None else estimate['half_width'],
                    onmi_max=float(row['onmi_max_mean']),
                    debris_pct=float(row['debris_pct']),
                    k=float(row['k']),
                    overlap_pct=float(row.get('overlap_pct', float('nan'))),
                    omega_min=(
                        float(row['omega_min'])
                        if row.get('omega_min') is not None
                        else None
                        if estimate is None
                        else estimate.get('min')
                    ),
                    onmi_max_min=(float(row['onmi_max_min']) if row.get('onmi_max_min') is not None else None),
                    omega_interval=_interval(row, 'omega', estimate),
                    onmi_max_interval=_interval(row, 'onmi_max'),
                ),
            )
    if not arms:
        listed = ', '.join(DIAGNOSTIC_ARMS)
        msg = f'no diagnostic results found; expected one of {listed} under {core.RUNS}/'
        raise MissingResultError(msg)
    return arms


def corpora() -> list[Corpus]:
    """Return the index of datasets that both papers report on.

    Returns:
        One row per dataset family, as `scripts/build_corpora.py` measured them.

    Raises:
        MissingResultError: if the index has not been built.

    """
    return [Corpus(**row) for row in run('corpora.json')]


def corpus_nodes(corpus: str = 'Enron (internal)') -> int:
    """Return the node count the diagnostics were measured on.

    The count is read from the result rows, not from the index of datasets.

    Arguments:
        corpus: a value of :data:`SHAPE_ROWS`.

    Returns:
        The number of nodes.

    Raises:
        ValueError: if `corpus` names no measured graph, or its configurations disagree on the count.
        MissingResultError: if the diagnostics have not been produced.

    """
    wanted = [key for key, name in SHAPE_ROWS.items() if name == corpus]
    if not wanted:
        listed = ', '.join(dict.fromkeys(SHAPE_ROWS.values()))
        msg = f'unknown corpus {corpus!r}; choose from {listed}'
        raise ValueError(msg)
    present = [(name, graph) for name, graph in wanted if (core.RUNS / name).exists()] or wanted
    counts = {int(row['n_nodes']) for name, graph in present for row in run(name) if row['graph'] == graph}
    if len(counts) != 1:
        msg = f'{corpus} arms disagree on the node count: {sorted(counts)}'
        raise ValueError(msg)
    return counts.pop()
