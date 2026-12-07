"""Core Sources Module."""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from typing import Any

from research_helpers.results import MissingResultError, Results

RUNS = Path('runs')
DATA = Path('data')
DBLP_SUITE = 'dblp_k60_seed*.json.gz'  # the DBLP validation suite
DBLP_DIR = 'dblp-k60x10d'  # the directory of the ten DBLP subsamples


class _Producers(dict[str, str]):
    """The command producing each result file, which refuses a file registered twice.

    A second command for the same file would otherwise replace the first, or be dropped by ``setdefault``, without a
    word, and a missing result would then be reported with the wrong command.
    """

    def __setitem__(self, key: str, value: str) -> None:
        """Register ``value`` as the command producing ``key``.

        Raises:
            ValueError: if ``key`` is already registered.

        """
        if key in self:
            msg = f'{key!r} is already registered, produced by {self[key]!r}'
            raise ValueError(msg)
        super().__setitem__(key, value)

    def update(self, *args: Any, **kwargs: str) -> None:
        """Register each command in turn, refusing a file already registered."""
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key: str, default: str) -> str:
        """Register the command like assignment, refusing a file already registered."""
        self[key] = default
        return default


PRODUCERS: dict[str, str] = {
    'corpora.json': 'python scripts/build_corpora.py',
    'timing.json': ('sbatch scripts/slurm/script.sbatch scripts/eval_timing.py --out runs/timing.json'),
    'pairing_gain.json': 'python scripts/eval_pairing.py --out runs/pairing_gain.json',
    'enron_diagnostics.json': (
        'sbatch scripts/slurm/script.sbatch scripts/eval_diagnostics.py '
        '--preset enron --out runs/enron_diagnostics.json'
    ),
    'enron_full_diagnostics.json': (
        'sbatch scripts/slurm/script.sbatch scripts/eval_diagnostics.py '
        '--preset enron-full --out runs/enron_full_diagnostics.json'
    ),
    'quality_validation.json': 'python scripts/validate_quality_measures.py --family lfr',
    'quality_validation_dblp.json': 'python scripts/validate_quality_measures.py --family dblp',
    'resolution_limit.json': 'python scripts/resolution_limit.py',
    'advogato_diagnostics_r3_permuted.json': (
        'sbatch scripts/slurm/script.sbatch scripts/eval_diagnostics.py --preset advogato '
        '--oslom-runs 3 --permute-weights 42 --out runs/advogato_diagnostics_r3_permuted.json'
    ),
    # `--oslom-runs 3` matches `enron_diagnostics.json`, the run it is paired with
    'enron_diagnostics_permuted.json': (
        'sbatch -t 0-04:00 --mem-per-cpu=32G scripts/slurm/script.sbatch '
        'scripts/eval_diagnostics.py --preset enron --oslom-runs 3 --permute-weights 42 '
        '--out runs/enron_diagnostics_permuted.json'
    ),
    'damping.json': 'python scripts/eval_damping.py --out runs/damping.json',
    'index_margin.json': 'python scripts/eval_index_margin.py --out runs/index_margin.json',
    'enron_hub_conditioning.json': (
        'sbatch -t 0-08:00 --mem-per-cpu=32G scripts/slurm/script.sbatch '
        'scripts/eval_hub_conditioning.py --dataset enron '
        '--options \'{"internal_only": true, "min_weight": 1}\' '
        '--connector jeff.skilling@enron.com --seeds 42 43 44 --oslom-runs 3 '
        '--out runs/enron_hub_conditioning.json'
    ),
    'enron_hub_conditioning_r10h50.json': (
        'sbatch -t 0-16:00 --mem-per-cpu=32G scripts/slurm/script.sbatch '
        'scripts/eval_hub_conditioning.py --dataset enron '
        '--options \'{"internal_only": true, "min_weight": 1}\' '
        '--connector jeff.skilling@enron.com --seeds 42 43 44 '
        '--out runs/enron_hub_conditioning_r10h50.json   # no --oslom-runs: OSLOM defaults'
    ),
    'enron_hub_conditioning_r10h10.json': (
        'sbatch -t 0-16:00 --mem-per-cpu=32G scripts/slurm/script.sbatch '
        'scripts/eval_hub_conditioning.py --dataset enron '
        '--options \'{"internal_only": true, "min_weight": 1}\' '
        '--connector jeff.skilling@enron.com --seeds 42 43 44 --oslom-runs 10 '
        '--out runs/enron_hub_conditioning_r10h10.json   # ~10 h 15 m'
    ),
    'enron_oslom_uw_laptop.json': (
        'python scripts/eval_diagnostics.py --preset enron --arms unweighted:oslom '
        '--oslom-runs 3 --out runs/enron_oslom_uw_laptop.json   # on a non-cluster machine'
    ),
    'index_debris.json': 'python scripts/eval_index_debris.py --out runs/index_debris.json',
    'margin_decomposition.json': ('python scripts/eval_margin_decomposition.py --out runs/margin_decomposition.json'),
    'method_comparison.json': 'python scripts/compare_methods.py',
    'method_comparison_om3.json': 'python scripts/compare_methods.py --suite lfr-om3',
    'method_comparison_sbm.json': 'python scripts/compare_methods.py --suite sbm',
    'accuracy_measures.json': 'python scripts/compare_accuracy_measures.py',
    'wikitopcats_comparison.json': 'python scripts/compare_wikitopcats.py',
    'email_eu_comparison.json': 'python scripts/compare_wikitopcats.py --corpus email-eu-core',
    'oslom_configuration.json': ('python scripts/analyse_oslom_sweep.py --out runs/oslom_configuration.json'),
    'repository_survey.json': 'python scripts/survey_repositories.py --out runs/repository_survey.json',
    'wlfr_oslom.json': 'python scripts/eval_weighted_oslom.py --workers 8 --out runs/wlfr_oslom.json',
    'wlfr_leiden_baseline.json': ('python scripts/eval_weighted_baseline.py --out runs/wlfr_leiden_baseline.json'),
    'consensus_curve_euemail.json': (
        'python scripts/analyse_consensus.py --prefix euemail_ --out runs/consensus_curve_euemail.json'
    ),
    'consensus_curve_advogato_undir.json': (
        'python scripts/analyse_consensus.py --prefix advogato_undir_ --out runs/consensus_curve_advogato_undir.json'
    ),
    'consensus_curve_enron_undir.json': (
        'python scripts/analyse_consensus.py --prefix enron_undir_ --out runs/consensus_curve_enron_undir.json'
    ),
    'consensus_curve_euemail_undir.json': (
        'python scripts/analyse_consensus.py --prefix euemail_undir_ --out runs/consensus_curve_euemail_undir.json'
    ),
    'consensus_curve_lfr30_undir.json': (
        'python scripts/analyse_consensus.py --prefix lfr30_undir_ --out runs/consensus_curve_lfr30_undir.json'
    ),
    'consensus_curve_lfr50_undir.json': (
        'python scripts/analyse_consensus.py --prefix lfr50_undir_ --out runs/consensus_curve_lfr50_undir.json'
    ),
    'consensus_curve_lfr60_undir.json': (
        'python scripts/analyse_consensus.py --prefix lfr60_undir_ --out runs/consensus_curve_lfr60_undir.json'
    ),
    'consensus_weighting_advogato.json': ('python scripts/eval_consensus_weighting.py --dataset advogato --workers 8'),
    # the real-data configurations, merged from `runs/c3/`
    'c3_advogato.json': 'python scripts/merge_real_weight_arms.py',
    'c3_enron.json': 'python scripts/merge_real_weight_arms.py',
    'c3_enron_full.json': 'python scripts/merge_real_weight_arms.py',
    'c3_controls.json': 'python scripts/merge_real_weight_arms.py',
    # Omega scored exactly, by moments, on the `runs/c3/` configurations that sampled it
    'c3_omega_exact.json': 'python scripts/score_weight_arms_omega_exact.py --workers 8',
    'planted_graphs.json': 'python scripts/build_corpora.py',
    'reference_graphs.json': 'python scripts/build_corpora.py',
    'corpus_weights.json': 'python scripts/build_corpora.py',
    'dblp_granularity.json': (
        'sbatch scripts/slurm/script.sbatch scripts/sweep_dblp_granularity.py --out runs/dblp_granularity.json'
    ),
    'stability_accuracy.json': 'python scripts/analyse_stability_accuracy.py',
    'stability_accuracy_om3.json': 'python scripts/analyse_stability_accuracy.py --suite lfr-om3',
    'stability_accuracy_sbm.json': 'python scripts/analyse_stability_accuracy.py --suite sbm',
}
# every registration from here on goes through the guard against a file registered twice
PRODUCERS = _Producers(PRODUCERS)
REPLICATED_COVER_RESULTS: dict[str, str] = {
    **{f'partition_ceiling{s}.json': f'partition_ceiling{s}_replicated.json' for s in ('', '_om3', '_sbm')},
    'overlap_recovery.json': 'overlap_recovery_replicated.json',
    'index_margin.json': 'index_margin_replicated.json',
    'omega_terms.json': 'omega_terms_replicated.json',
    'collapse_rules.json': 'collapse_rules_replicated.json',
    'margin_decomposition.json': 'margin_decomposition_replicated.json',
}
PRODUCERS.update(
    {
        **{
            f'partition_ceiling{s}_replicated.json': f'python scripts/eval_partition_ceiling.py --suite {f}-replicated --workers 10'  # noqa: E501
            for s, f in (('', 'lfr-om2'), ('_om3', 'lfr-om3'), ('_sbm', 'sbm'))
        },
        'overlap_recovery_replicated.json': 'python scripts/eval_overlap_recovery.py --suite lfr-om2-replicated --workers 10',
        'index_margin_replicated.json': 'python scripts/eval_index_margin.py --replicated',
        'omega_terms_replicated.json': 'python scripts/eval_omega_terms.py --workers 10 --replicated',
        'collapse_rules_replicated.json': 'python scripts/eval_collapse_rules.py --workers 10 --replicated',
        'margin_decomposition_replicated.json': 'python scripts/eval_margin_decomposition.py --replicated',
    }
)
_FIRST_REALISATION = False
PLANTED_SUITE_NODES = 1000  # nodes per graph in the planted suites
MIXING = 'requested'  # the mixing parameter read by every threshold and subset, one of :data:`MIXING_CHOICES`
MIXING_CHOICES = ('requested', 'realised')
_PLANTED_CACHE: dict[tuple[str, int], dict[str, PlantedGraph]] = {}
ACCURACY_INDICES = ('omega', 'onmi', 'f1')  # the three accuracy indices
INDEX_SELECTIONS = ('omega', 'own')  # the setting used to read a second index
SELECTION_PROTOCOLS = ('oracle', 'heldout_graph', 'heldout_mu', 'default', 'median_setting')
BASELINE = 'Leiden'
FAMILY_METHODS: tuple[str, ...] = ('CPMd', 'link communities', 'CoDA')
SECOND_BASELINES: tuple[str, ...] = ('Infomap', 'DC-SBM')  # the two controls
PENDING_CONTROLS: tuple[str, ...] = ()
# the three main planted families
COMPARISON_SUITES: dict[str, str] = {
    'lfr-om2': 'method_comparison_replicated.json',
    'lfr-om3': 'method_comparison_om3_replicated.json',
    'sbm': 'method_comparison_sbm_replicated.json',
}
FIRST_REALISATION_SUITES: dict[str, str] = {
    'lfr-om2-r0': 'method_comparison.json',
    'lfr-om3-r0': 'method_comparison_om3.json',
    'sbm-r0': 'method_comparison_sbm.json',
}
CAP_SUITES: dict[str, str] = {
    'lfr-om4': 'method_comparison_om4_replicated.json',
    'lfr-om5': 'method_comparison_om5_replicated.json',
}
MULTIPLICITY_SUITES: dict[int, str] = {2: 'lfr-om2', 3: 'lfr-om3', 4: 'lfr-om4', 5: 'lfr-om5'}
SCALE_SUITES: dict[str, str] = {
    'lfr10k': 'method_comparison_lfr10k_replicated.json',
    'lfr50k': 'method_comparison_lfr50k_replicated.json',
}
PROJECTION_SUITES: dict[str, str] = {'lfr-om2-undirected': 'method_comparison_undirected.json'}
SPARSE_SUITES: dict[str, str] = {'lfr-sparse': 'method_comparison_sparse_replicated.json'}
WEIGHTED_SUITE_DEPTH: dict[str, float] = {'runs': 10.0, 'higher_runs': 50.0}
DETECTABLE_MU = 0.5
# the shape table's row for each measured graph
SHAPE_ROWS: dict[tuple[str, str], str] = {
    **{
        key: corpus
        for c3, stem, graph, corpus in (
            ('c3_advogato.json', 'advogato', 'advogato', 'Advogato'),
            ('c3_enron.json', 'enron', 'enron', 'Enron (internal)'),
            ('c3_enron_full.json', 'enron_full', 'enron', 'Enron (full)'),
        )
        for key in [
            (c3, graph),
            *(
                (f'c19/{stem}_{short}_{arm}.json', graph)
                for short in ('egosplit', 'cddawn')
                for arm in ('unweighted', 'weighted')
            ),
        ]
    },
}
# the label of each configuration of the weighted suite
WEIGHTED_ARMS: dict[tuple[str, str], str] = {
    ('OSLOM', 'unweighted'): 'OSLOM, weights dropped',
    ('OSLOM', 'weighted'): 'OSLOM, weights used',
    ('Leiden', 'unweighted'): 'Leiden, weights dropped',
    ('Leiden', 'weighted'): 'Leiden, weights used',
}
# the setting fields of the weighted OSLOM sweep
WEIGHTED_SETTINGS = ('threshold', 'coverage')
STABILITY_SUITES: dict[str, str] = {
    'lfr-om2': 'stability_accuracy_replicated.json',
    'lfr-om3': 'stability_accuracy_om3_replicated.json',
    'sbm': 'stability_accuracy_sbm_replicated.json',
}
FIRST_REALISATION_STABILITY: dict[str, str] = {
    'lfr-om2-r0': 'stability_accuracy.json',
    'lfr-om3-r0': 'stability_accuracy_om3.json',
    'sbm-r0': 'stability_accuracy_sbm.json',
}
REALDATA_CONFIG_SUITES: dict[str, str] = {
    'lfr-om2': 'stability_accuracy_realdata.json',
    'lfr-om3': 'stability_accuracy_om3_realdata.json',
    'sbm': 'stability_accuracy_sbm_realdata.json',
}
CONTROL_ARM = 'none'  # the unweighted control configuration
# the fewest distinct values each quantity must take over a graph's settings for a rank correlation to be reported
MIN_DISTINCT = 3
STABILITY_STRATA: tuple[tuple[str, Any], ...] = (
    ('all', lambda _mu: True),
    ('detectable', lambda mu: mu <= DETECTABLE_MU),
    ('beyond', lambda mu: mu > DETECTABLE_MU),
)
PLANTED_FAMILIES: dict[str, tuple[str, str]] = {
    'lfr-om2': ('lfr-benchmarks/index.json', 'lfr-benchmarks/r[0-9][0-9]_index.json'),
    'lfr-om3': ('lfr-benchmarks/om3_index.json', 'lfr-benchmarks/r[0-9][0-9]_om3_index.json'),
    'sbm': ('sbm-benchmarks/sbm_index.json', 'sbm-benchmarks/r[0-9][0-9]_sbm_index.json'),
    'weighted': ('lfr-benchmarks/windex.json', 'lfr-benchmarks/r[0-9][0-9]_windex.json'),
}
# candidate measures
COARSENESS_MEASURES = ('effective_resolution_per_kn', 'resolved_fraction', 'substantive_per_kn')
# Leiden's resolutions 2.5-8 on the weighted suite
WEIGHTED_BATTERY_EXTENDED = 'weighted_battery_extended.json'
# the OSLOM setting for the Enron configurations
ENRON_SETTING: dict[str, float] = {'threshold': 0.1, 'coverage': 0.5, 'runs': 3.0, 'higher_runs': 3.0}
OSLOM_DEFAULT = (0.1, 0.5)
SETTINGS = ('RUNS', 'DATA', 'MIXING', '_FIRST_REALISATION')


@contextmanager
def first_realisation() -> Generator[None, None, None]:
    """Read the cover-based results of each family's first realization alone inside the block."""
    global _FIRST_REALISATION  # noqa: PLW0603
    previous, _FIRST_REALISATION = _FIRST_REALISATION, True
    try:
        yield
    finally:
        _FIRST_REALISATION = previous


def run(name: str) -> Any:
    """Read a result file from ``runs/``.

    A cover-based result is read over ten realizations unless inside :func:`first_realisation`.

    Arguments:
        name: the file name, e.g. ``'damping.json'``.

    Returns:
        The parsed JSON.

    Raises:
        MissingResultError: if it is absent, naming the command that produces it.

    """
    if not _FIRST_REALISATION:
        name = REPLICATED_COVER_RESULTS.get(name, name)
    # a registry of this one file, in the current run folder, possibly pointed at a fixture by a test
    command = PRODUCERS.get(name)
    if command is not None:
        return Results(RUNS, {name: command}).read(name)
    try:
        return Results(RUNS).read(name)
    except MissingResultError as error:
        # the package's message points to Results.register, and this project registers in PRODUCERS
        msg = f'{RUNS / name} not found, and no producer is registered for it in coverchecks.report.sources.PRODUCERS'
        raise MissingResultError(msg, path=error.path) from None


def _gzipped_json(path: Path) -> Any:
    """Read a gzipped JSON payload."""
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def mixing_parameter(requested: float, realised: float) -> float:
    """Return whichever of the two mixing parameters is declared by :data:`MIXING`.

    Raises:
        MissingResultError: if the realized value is wanted and was not recorded (NaN).
        ValueError: if :data:`MIXING` is not one of :data:`MIXING_CHOICES`.

    """
    if MIXING == 'requested':
        return requested
    if MIXING != 'realised':
        msg = f'MIXING must be one of {MIXING_CHOICES}, not {MIXING!r}'
        raise ValueError(msg)
    if math.isnan(realised):
        msg = (
            f'no realized mixing parameter recorded for a graph at requested mu {requested}. '
            f'Run {PRODUCERS["planted_graphs.json"]}'
        )
        raise MissingResultError(msg)
    return realised


@contextmanager
def declared_mixing(choice: str) -> Generator[None, None, None]:
    """Read every threshold on the mixing parameter `choice` inside the block.

    Raises:
        ValueError: if `choice` is not one of :data:`MIXING_CHOICES`.

    """
    global MIXING  # noqa: PLW0603 -- the one declared setting, swapped for a comparison and restored
    if choice not in MIXING_CHOICES:
        msg = f'choose from {MIXING_CHOICES}, not {choice!r}'
        raise ValueError(msg)
    previous, MIXING = MIXING, choice
    try:
        yield
    finally:
        MIXING = previous


@dataclass(frozen=True)
class PlantedGraph:
    """A planted graph, measured by its suite's build script."""

    stem: str
    # the index file it was read from, relative to `data/`
    index: str
    requested_mu: float
    realised_mu: float
    overlap_pct: float
    n_nodes: int
    n_edges: int
    n_communities: int
    mean_degree: float
    realisation: int = 0
    # the weights' contrast parameter, realized external share, and realized contrast, None if unweighted
    weight_mu: float | None = None
    realised_weight_mu: float | None = None
    weight_contrast: float | None = None
    # the percentage of arcs with a reverse arc
    reciprocity_pct: float | None = None


def planted_graphs() -> dict[str, PlantedGraph]:
    """Return every planted graph by stem, from `runs/planted_graphs.json`.

    Raises:
        MissingResultError: if the index has not been written.

    """
    path = RUNS / 'planted_graphs.json'
    if not path.exists():
        run('planted_graphs.json')  # raises, naming the producer
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _PLANTED_CACHE:
        fields = set(PlantedGraph.__dataclass_fields__)
        _PLANTED_CACHE.clear()
        _PLANTED_CACHE[key] = {
            row['stem']: PlantedGraph(**{k: v for k, v in row.items() if k in fields})
            for row in run('planted_graphs.json')
        }
    return _PLANTED_CACHE[key]


def _realised_mu() -> dict[str, float]:
    """Return realized mixing by stem, or an empty mapping where the planted index has not been written."""
    try:
        return {stem: graph.realised_mu for stem, graph in planted_graphs().items()}
    except MissingResultError:
        return {}


@dataclass(frozen=True)
class Score:
    """A method's matched-protocol score on one planted graph."""

    method: str
    stem: str
    mu: float
    planted_overlap: float
    gt_omega: float
    # the same graph under the unmatched protocol, the best single run over seeds and settings
    gt_omega_lottery: float = 0.0
    # the single runs given to the method on this graph
    runs: int = 0
    # the communities returned, averaged over the method's whole grid and not at its best setting
    k: float = 0.0
    # the communities planted in the graph
    planted_k: float = 0.0
    # measured on the built graph, NaN where the planted index lacks the stem
    realised_mu: float = math.nan
    # NMI_max and F1 at the setting selected by Omega, and each at its own best, NaN where the file lacks them
    gt_onmi_at_omega: float = math.nan
    gt_f1_at_omega: float = math.nan
    gt_onmi: float = math.nan
    gt_f1: float = math.nan
    # Omega under the protocols other than the oracle, NaN where the file lacks them or the default is not in the grid
    gt_omega_heldout_graph: float = math.nan
    gt_omega_heldout_mu: float = math.nan
    gt_omega_default: float = math.nan
    gt_omega_median_setting: float = math.nan
    # the setting selected by the matched protocol, the first of any tied on Omega
    selected_setting: tuple[tuple[str, Any], ...] = ()
    # the protocols with a score sampled by the harness and scored exactly by nothing
    sampled_readings: tuple[str, ...] = ()
    # the communities returned at the selected setting, averaged over seeds and tied settings
    k_selected: float = math.nan

    @property
    def mixing(self) -> float:
        """Return the mixing parameter declared by :data:`MIXING`, read by every threshold."""
        return mixing_parameter(self.mu, self.realised_mu)

    def accuracy(self, index: str = 'omega', selection: str = 'omega', protocol: str = 'oracle') -> float:
        """Return the score under `index`, at the setting selected by Omega or at the index's own best.

        Arguments:
            index: one of :data:`ACCURACY_INDICES`.
            selection: one of :data:`INDEX_SELECTIONS`.
            protocol: one of :data:`SELECTION_PROTOCOLS`, only the oracle for an index other than Omega.

        Raises:
            ValueError: for an unknown index, selection, or protocol, a protocol not recorded for the index, or a
                sampled Omega score.

        """
        if index not in ACCURACY_INDICES or selection not in INDEX_SELECTIONS:
            msg = f'index must be one of {ACCURACY_INDICES} and selection one of {INDEX_SELECTIONS}'
            raise ValueError(msg)
        if protocol not in SELECTION_PROTOCOLS:
            msg = f'protocol must be one of {SELECTION_PROTOCOLS}, not {protocol!r}'
            raise ValueError(msg)
        if index == 'omega' and protocol in self.sampled_readings:
            # a sampled score must be scored exactly (`scripts/score_exact_accuracy.py`)
            msg = f'{self.method} on {self.stem}: the {protocol} reading rests on a sampled Omega cell'
            raise ValueError(msg)
        if protocol != 'oracle':
            if index != 'omega':
                msg = f'the {protocol} protocol is recorded for omega only'
                raise ValueError(msg)
            return getattr(self, f'gt_omega_{protocol}')
        if index == 'omega':
            return self.gt_omega
        return getattr(self, f'gt_{index}_at_omega' if selection == 'omega' else f'gt_{index}')


def method_scores(suite: str = 'lfr-om2', *, methods: Collection[str] | None = None) -> list[Score]:
    """Return every method's score on every planted graph, under one matched protocol.

    Arguments:
        suite: the planted suite, a key of :data:`COMPARISON_SUITES` or of another suite table.
        methods: the methods to return, by default all but :data:`FAMILY_METHODS`, :data:`SECOND_BASELINES`, and
            :data:`PENDING_CONTROLS`.

    Returns:
        One :class:`Score` per method and graph.

    Raises:
        MissingResultError: if the comparison has not been produced.
        KeyError: if `suite` names no registered family.

    """
    realised = _realised_mu()
    return [
        Score(
            method=row['method'],
            stem=row['stem'],
            mu=float(row['mu']),
            planted_overlap=float(row['planted_overlap']),
            gt_omega=float(row['gt_omega']),
            gt_omega_lottery=float(row['gt_omega_lottery']),
            runs=int(row['runs']),
            k=float(row['k']),
            planted_k=float(row['planted_k']),
            realised_mu=realised.get(row['stem'], math.nan),
            **{
                field: math.nan if row.get(field) is None else float(row[field])
                for field in (
                    'gt_onmi_at_omega',
                    'gt_f1_at_omega',
                    'gt_onmi',
                    'gt_f1',
                    'k_selected',
                    *(f'gt_omega_{p}' for p in SELECTION_PROTOCOLS[1:]),
                )
            },
            selected_setting=tuple(sorted((key, value) for key, value in (row.get('selected_setting') or {}).items())),
            sampled_readings=tuple(row.get('sampled_readings') or ()),
        )
        for row in run(
            {
                **COMPARISON_SUITES,
                **FIRST_REALISATION_SUITES,
                **CAP_SUITES,
                **SPARSE_SUITES,
                **SCALE_SUITES,
                **PROJECTION_SUITES,
            }[suite]
        )['rows']
        if (
            row['method'] not in (*FAMILY_METHODS, *SECOND_BASELINES, *PENDING_CONTROLS)
            if methods is None
            else row['method'] in methods
        )
    ]


@dataclass(frozen=True)
class GeneralisationCell:
    """A planted family's margin over the baseline at one planted-overlap level."""

    suite: str
    planted_overlap: float
    graphs: int
    method_mean: float
    baseline_mean: float
    # paired graph by graph, not a difference of the two means above
    margin: float
    # the standard deviation of the paired per-graph margins
    margin_sd: float
    margin_min: float
    wins: int


def generalisation(
    method: str = 'OSLOM', mu_max: float = 0.5, *, first_realisation: bool = False
) -> list[GeneralisationCell]:
    """Compare a method's margin over the baseline across every planted family.

    The comparison is restricted to `mu <= mu_max` and to graphs with planted overlap, and is reported by
    planted-overlap level.

    Arguments:
        method: the method to difference against :data:`BASELINE`.
        mu_max: the largest mixing parameter to include.
        first_realisation: read each family's first realization alone.

    Returns:
        One entry per (family, planted-overlap level), labelled with the family's :data:`COMPARISON_SUITES` key even
        under `first_realisation`.

    Raises:
        MissingResultError: if any family's comparison has not been produced.

    """
    cells = []
    for suite in COMPARISON_SUITES:
        scores = method_scores(f'{suite}-r0' if first_realisation else suite, methods=(method, BASELINE))
        by_graph: dict[str, dict[str, Score]] = defaultdict(dict)
        for score in scores:
            by_graph[score.stem][score.method] = score
        levels = sorted({s.planted_overlap for s in scores if s.planted_overlap > 0})
        for level in levels:
            paired = [
                (row[method], row[BASELINE])
                for row in by_graph.values()
                if method in row
                and BASELINE in row
                and row[method].planted_overlap == level
                and row[method].mixing <= mu_max
            ]
            if not paired:
                continue
            margins = [mine.gt_omega - base.gt_omega for mine, base in paired]
            mean_margin = sum(margins) / len(margins)
            variance = sum((m - mean_margin) ** 2 for m in margins) / (len(margins) - 1)
            cells.append(
                GeneralisationCell(
                    suite=suite,
                    planted_overlap=level,
                    graphs=len(paired),
                    method_mean=sum(m.gt_omega for m, _ in paired) / len(paired),
                    baseline_mean=sum(b.gt_omega for _, b in paired) / len(paired),
                    margin=mean_margin,
                    margin_sd=variance**0.5,
                    margin_min=min(margins),
                    wins=sum(1 for m in margins if m > 0),
                ),
            )
    return cells


def margin_over_baseline(scores: list[Score], method: str) -> list[Score]:
    """Return a method's score minus the baseline's, graph by graph.

    Arguments:
        scores: as returned by :func:`method_scores`.
        method: the method to difference against :data:`BASELINE`.

    Returns:
        One :class:`Score` per graph, with the margin as its `gt_omega`.

    Raises:
        ValueError: if a graph carries no baseline score to pair against.

    """
    baseline = {s.stem: s.gt_omega for s in scores if s.method == BASELINE}
    paired = []
    for score in scores:
        if score.method != method:
            continue
        if score.stem not in baseline:
            msg = f'{score.stem} has no {BASELINE} score to pair {method} against'
            raise ValueError(msg)
        paired.append(replace(score, gt_omega=score.gt_omega - baseline[score.stem]))
    return paired


@dataclass(frozen=True)
class WeightArm:
    """A weight configuration's accuracy and detected overlap on one planted graph."""

    arm: str
    stem: str
    mu: float
    planted_overlap: float
    gt_omega: float
    # the mean over every setting of the graph, not at the best, NaN where the run lacks the column
    overlap_pct: float
    realised_mu: float = math.nan

    @property
    def mixing(self) -> float:
        """Return the mixing parameter declared by :data:`MIXING`."""
        return mixing_parameter(self.mu, self.realised_mu)


def _battery_stem(cell: dict[str, Any]) -> str:
    """Return a `weighted_battery.json` record's graph stem in the planted index's form, such as `r03_wlfr_...`."""
    return cell['graph'] if int(cell['realisation']) == 0 else f'r{int(cell["realisation"]):02d}_{cell["graph"]}'


def _battery_arms(method: str, *, extended: bool = False) -> dict[tuple[str, str], dict[str, Any]]:
    """Return every setting of one method's two weight configurations on every realization of the weighted suite.

    Arguments:
        method: 'OSLOM' or 'Leiden'.
        extended: also read :data:`WEIGHTED_BATTERY_EXTENDED`, refusing a setting found in both files.

    Returns:
        (configuration, stem) -> the graph's requested mu and planted overlap, and for each setting the seed-mean
        accuracy and detected overlap, with OSLOM at :data:`WEIGHTED_SUITE_DEPTH`.

    """
    data = run('weighted_battery.json')
    accuracy, overlap = data['fields'].index('accuracy'), data['fields'].index('overlap_pct')
    cells = data['cells']
    if extended:
        extension = run(WEIGHTED_BATTERY_EXTENDED)
        if extension['fields'] != data['fields']:
            msg = f'{WEIGHTED_BATTERY_EXTENDED} records different fields from weighted_battery.json'
            raise ValueError(msg)
        cells = cells + extension['cells']
        settings = [(c['method'], _battery_stem(c), tuple(sorted(c['setting'].items()))) for c in cells]
        if len(set(settings)) != len(settings):
            msg = f'a setting of the weighted suite is in both weighted_battery.json and {WEIGHTED_BATTERY_EXTENDED}'
            raise ValueError(msg)
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for cell in cells:
        if cell['method'] != method or any(cell['setting'].get(k, v) != v for k, v in WEIGHTED_SUITE_DEPTH.items()):
            continue
        stem = _battery_stem(cell)
        for arm in ('unweighted', 'weighted'):
            entry = grouped.setdefault(
                (arm, stem),
                {
                    'mu': float(cell['mu']),
                    'planted_overlap': float(cell['planted_overlap_pct']),
                    'accuracy': [],
                    'overlap': [],
                },
            )
            entry['accuracy'].append(float(cell[arm][accuracy]))
            if cell[arm][overlap] is not None:
                entry['overlap'].append(float(cell[arm][overlap]))
    return grouped


def weight_arms() -> list[WeightArm]:
    """Return both OSLOM weight configurations on the weighted planted suite.

    The configurations are read from `weighted_battery.json` at :data:`WEIGHTED_SUITE_DEPTH`, or from `wlfr_oslom.json`
    inside :func:`first_realisation`.

    Returns:
        One :class:`WeightArm` per configuration and graph.

    Raises:
        MissingResultError: if the weighted sweep has not been produced.

    """
    if not _FIRST_REALISATION:
        realised = _realised_mu()
        arms = [
            WeightArm(
                arm=arm,
                stem=stem,
                mu=entry['mu'],
                planted_overlap=entry['planted_overlap'],
                gt_omega=max(entry['accuracy']),
                overlap_pct=fmean(entry['overlap']) if entry['overlap'] else math.nan,
                realised_mu=realised.get(stem, math.nan),
            )
            for (arm, stem), entry in _battery_arms('OSLOM').items()
        ]
        return sorted(arms, key=lambda a: (a.arm, a.mu, a.planted_overlap, a.stem))
    rows = run('wlfr_oslom.json')
    realised = _realised_mu()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row['arm'], row['stem']), []).append(row)

    arms = []
    for (arm, stem), cells in grouped.items():
        by_setting: dict[tuple, list[float]] = {}
        for cell in cells:
            key = tuple(cell[field] for field in WEIGHTED_SETTINGS)
            by_setting.setdefault(key, []).append(float(cell['gt_omega']))
        overlaps = [float(c['overlap_pct']) for c in cells if 'overlap_pct' in c]
        arms.append(
            WeightArm(
                arm=arm,
                stem=stem,
                mu=float(cells[0]['mu']),
                planted_overlap=100.0 * float(cells[0]['on']) / PLANTED_SUITE_NODES,
                gt_omega=max(sum(v) / len(v) for v in by_setting.values()),
                overlap_pct=sum(overlaps) / len(overlaps) if overlaps else float('nan'),
                realised_mu=realised.get(stem, math.nan),
            ),
        )
    return sorted(arms, key=lambda a: (a.arm, a.mu, a.planted_overlap))


@dataclass(frozen=True)
class WeightedSuite:
    """A configuration's accuracy on the weighted planted suite, whole and on one subset."""

    arm: str
    graphs: int
    whole: float
    # over the overlapping graphs at or below :data:`DETECTABLE_MU`
    subset: float
    subset_graphs: int


def _baseline_weight_arms() -> dict[str, dict[str, Any]]:
    """Reduce the baseline's weighted-suite runs like OSLOM's.

    The runs are read from `weighted_battery.json` and its extension, or from `wlfr_leiden_baseline.json` inside
    :func:`first_realisation`. The `'_keep'` entry maps each stem to its mixing parameter and planted overlap.
    """
    if not _FIRST_REALISATION:
        realised = _realised_mu()
        scores: dict[str, dict[str, Any]] = {}
        keep: dict[str, tuple[float, float]] = {}
        for (arm, stem), entry in _battery_arms('Leiden', extended=True).items():
            scores.setdefault(arm, {})[stem] = max(entry['accuracy'])
            keep[stem] = (mixing_parameter(entry['mu'], realised.get(stem, math.nan)), entry['planted_overlap'])
        scores['_keep'] = keep
        return scores
    grouped: dict[tuple[str, str], dict[Any, list[float]]] = {}
    keep: dict[str, tuple[float, float]] = {}
    realised = _realised_mu()
    for row in run('wlfr_leiden_baseline.json'):
        by_setting = grouped.setdefault((row['mode'], row['stem']), {})
        by_setting.setdefault(row['resolution'], []).append(float(row['gt_omega']))
        mixing = mixing_parameter(float(row['mu']), realised.get(row['stem'], math.nan))
        keep[row['stem']] = (mixing, float(row['planted_overlap']))
    scores: dict[str, dict[str, Any]] = {}
    for (mode, stem), by_setting in grouped.items():
        scores.setdefault(mode, {})[stem] = max(sum(v) / len(v) for v in by_setting.values())
    scores['_keep'] = keep
    return scores


def weighted_method_arms(method: str) -> dict[str, dict[str, tuple[float, float]]]:
    """Return a method's two weight configurations, as configuration -> stem -> (matched-protocol Omega, overlap).

    The overlap is the detected overlap in percent. Stems are named by :func:`_battery_stem`, so the configurations
    pair with OSLOM's and the baseline's graph by graph.
    """
    arms: dict[str, dict[str, tuple[float, float]]] = {}
    for cell in run('weighted_methods.json')['cells']:
        if cell['method'] != method:
            continue
        for arm in ('unweighted', 'weighted'):
            arms.setdefault(arm, {})[_battery_stem(cell)] = (cell[arm]['accuracy'], cell[arm]['overlap_pct'])
    if not arms:
        msg = f'weighted_methods.json holds no {method}'
        raise MissingResultError(msg)
    return arms


def weighted_suite(methods: Sequence[str] = ()) -> list[WeightedSuite]:
    """Return every configuration of the weighted suite, ordered from the best on the whole suite.

    Arguments:
        methods: further methods from :data:`WEIGHTED_METHODS` beside OSLOM and the baseline.

    Returns:
        One :class:`WeightedSuite` per configuration.

    Raises:
        MissingResultError: if a weighted sweep has not been produced.
        ValueError: if a further method's graphs are not the suite's.

    """
    baseline = _baseline_weight_arms()
    keep = baseline.pop('_keep')
    detector: dict[str, dict[str, float]] = {}
    for arm in weight_arms():
        detector.setdefault(arm.arm, {})[arm.stem] = arm.gt_omega
        keep.setdefault(arm.stem, (arm.mixing, arm.planted_overlap))
    labels = dict(WEIGHTED_ARMS)
    others: dict[str, dict[str, dict[str, float]]] = {}
    for method in methods:
        arms = weighted_method_arms(method)
        for arm, scores in arms.items():
            if set(scores) != set(detector[arm]):
                msg = f"{method}'s {arm} arm covers {len(scores)} graphs, not the suite's {len(detector[arm])}"
                raise ValueError(msg)
        others[method] = {arm: {stem: value[0] for stem, value in scores.items()} for arm, scores in arms.items()}
        labels[method, 'unweighted'] = f'{method}, weights dropped'
        labels[method, 'weighted'] = f'{method}, weights used'

    rows = []
    for (method, mode), label in labels.items():
        scores = (detector if method == 'OSLOM' else others.get(method, baseline))[mode]
        subset = [value for stem, value in scores.items() if keep[stem][0] <= DETECTABLE_MU and keep[stem][1] > 0]
        rows.append(
            WeightedSuite(
                arm=label,
                graphs=len(scores),
                whole=sum(scores.values()) / len(scores),
                subset=sum(subset) / len(subset),
                subset_graphs=len(subset),
            ),
        )
    return sorted(rows, key=lambda r: r.whole, reverse=True)


@dataclass(frozen=True)
class SettingPoint:
    """A setting of one method on one planted graph, with its reference-free quantities and its accuracy."""

    method: str
    stem: str
    mu: float
    planted_overlap: float
    realisation: int
    arm: str
    setting: tuple[tuple[str, Any], ...]
    # Omega against the planted cover, as a mean over seeds
    accuracy: float
    # the mean pairwise Omega between the seeds' covers
    stability: float
    q_ov: float
    # the percentage of communities with at most five members, as a mean over seeds, None without covers
    debris_pct: float | None
    k: float
    overlap_pct: float
    realised_mu: float = math.nan
    # the three measures of `coverchecks.diagnostics.resolution`, as means over seeds, None where absent
    resolution: dict[str, float] | None = None
    # the communities of at least 20 members, as a mean over seeds, None where the analysis lacks it
    k_above_floor: float | None = None

    @property
    def mixing(self) -> float:
        """Return the mixing parameter declared by :data:`MIXING`."""
        return mixing_parameter(self.mu, self.realised_mu)


def _stability_file(suite: str) -> str:
    """Return the file read by a stability suite key, for a family, its first realization (`-r0`), or `-realdata`."""
    if suite.endswith('-realdata'):
        return REALDATA_CONFIG_SUITES[suite.removesuffix('-realdata')]
    return {**STABILITY_SUITES, **FIRST_REALISATION_STABILITY}[suite]


def setting_points(suite: str = 'lfr-om2', *, control_only: bool = True) -> list[SettingPoint]:
    """Read every setting of every sweep method on one planted family.

    Arguments:
        suite: a key of :data:`STABILITY_SUITES`.
        control_only: keep only the unweighted control configuration.

    Returns:
        One point per (method, graph, configuration, setting).

    Raises:
        MissingResultError: if the family has not been collected.
        KeyError: if `suite` names no registered family.

    """
    realised = _realised_mu()
    return [
        SettingPoint(
            method=row['method'],
            stem=row['stem'],
            mu=float(row['mu']),
            planted_overlap=float(row['planted_overlap']),
            realisation=int(row['realisation']),
            arm=row['arm'],
            setting=tuple(sorted(row['setting'].items())),
            accuracy=float(row['accuracy']),
            stability=float(row['stability']),
            q_ov=float(row['q_ov']),
            debris_pct=float(row['debris_pct']) if 'debris_pct' in row else None,
            k=float(row['k']),
            overlap_pct=float(row['overlap_pct']),
            realised_mu=realised.get(row['stem'], math.nan),
            resolution=({m: float(row[m]) for m in COARSENESS_MEASURES} if COARSENESS_MEASURES[0] in row else None),
            k_above_floor=float(row['k_above_floor']) if 'k_above_floor' in row else None,
        )
        for row in run(_stability_file(suite))['rows']
        if not control_only or row['arm'] == CONTROL_ARM
    ]


def _by_graph(points: list[SettingPoint], method: str) -> dict[str, list[SettingPoint]]:
    grouped: dict[str, list[SettingPoint]] = defaultdict(list)
    for point in points:
        if point.method == method:
            grouped[point.stem].append(point)
    return dict(grouped)


def _spearman(xs: list[float], ys: list[float]) -> float:
    from scipy.stats import spearmanr  # noqa: PLC0415

    return float(spearmanr(xs, ys)[0])
