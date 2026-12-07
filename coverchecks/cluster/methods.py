"""Method dispatch for the cluster harness."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.consensus import CONSENSUS_GRAPH, consensus_cover
from coverchecks.methods.cd_dawn import cd_dawn
from coverchecks.methods.coda import DEFAULT_K, STOCK_SELECTION_KS, coda, relative_k
from coverchecks.methods.cpmd import cpmd, cpmd_no_giant
from coverchecks.methods.dcsbm import dcsbm_partition
from coverchecks.methods.ego_splitting import _leiden, ego_split
from coverchecks.methods.infomap_detector import DEFAULT_MARKOV_TIME, DEFAULT_TRIALS, infomap_partition
from coverchecks.methods.link_communities import DEFAULT_DIRWEIGHT, DENSITY, HEIGHT, RELATIVE, link_communities
from coverchecks.methods.oslom import DEFAULT_BINARY, oslom
from coverchecks.metrics.cluster_stats import cluster_stats, cover_shape
from coverchecks.metrics.covers import comms_dict_to_nodes, nodes_to_comms_dict
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.scoring import (
    STABILITY_METRICS,
    _score_against_reference,
    _shape_summary,
    _summarize,
    cover_measures,
    detection_view,
    flatten_arms,
    reference_sampling_note,
    score_parameter_set,
    stability_summary,
    summarize_measures,
)
from coverchecks.werw import weighted_by_werw

Detector = Callable[[nx.Graph | nx.DiGraph, dict[str, Any], int], dict[int, list[Any]]]

# WERW configurations: 'none' (unweighted), 'reinforced' (De Meo et al.'s Algorithm 1), and 'uniform' (Definition 3)
_WERW_ARMS = {'none', 'reinforced', 'uniform'}


def _oslom_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run OSLOM, optionally on a WERW-Kpath pre-weighted copy of the graph.

    The WERW settings arrive as flat keys or bundled under `werw_arm`,
    and the WERW seed is the run seed.
    """
    bundle = params.get('werw_arm') or {}
    if bundle:
        params = {**params, **bundle}
    arm = params.get('werw', 'none')
    if arm not in _WERW_ARMS:
        msg = f'werw must be one of {sorted(_WERW_ARMS)}, got {arm!r}'
        raise ValueError(msg)
    if arm != 'none' and 'weights' in params:
        # WERW writes its own weights
        msg = 'werw pre-weighting and a weights mode are separate arms. Set one'
        raise ValueError(msg)

    # `weights` (`none`, `real`, `permuted`, or `constant`, with `weights_seed`) selects the weights available to OSLOM
    # without it, the older configs' `weight` key is honoured
    work, weight = detection_view(graph, params)
    if arm != 'none':
        work = weighted_by_werw(
            graph,
            attribute='weight',
            reinforce=(arm == 'reinforced'),
            traversal=params.get('werw_traversal', 'both'),
            kappa=params.get('werw_kappa', 20),
            source=params.get('werw_source', 'degree'),
            walks=params.get('werw_walks'),
            seed=seed,
        )
        weight = 'weight'

    return oslom(
        work,
        weight=weight,
        threshold=params.get('threshold', 0.1),
        coverage=params.get('coverage', 0.5),
        runs=params.get('runs', 10),
        higher_runs=params.get('higher_runs', 50),
        level=params.get('level', 0),
        min_community_size=params.get('min_community_size', 1),
        seed=seed,
        # from the environment
        timeout=params.get('timeout', stream_timeout()),
    )


class _OslomStreamDetector:
    """OSLOM as a consensus base method.

    Exposed as a callable that can be pickled. With `weighted`, weights are read only from
    a graph carrying :data:`coverchecks.consensus.CONSENSUS_GRAPH`, never from the input graph.
    """

    # OSLOM's `-r` and `-hr` for a consensus base run
    DEFAULT_BASE_RUNS = 3

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params

    def __call__(
        self,
        graph: nx.Graph | nx.DiGraph,
        seed: int,
    ) -> dict[int, list[Any]]:
        use_weights = self.params.get('weighted', False) and graph.graph.get(CONSENSUS_GRAPH, False)
        runs = self.params.get('runs', self.DEFAULT_BASE_RUNS)
        return oslom(
            graph,
            weight='weight' if use_weights else None,
            threshold=self.params.get('threshold', 0.1),
            coverage=self.params.get('coverage', 0.5),
            runs=runs,
            higher_runs=self.params.get('higher_runs', runs),
            seed=seed,
            timeout=self.params.get('timeout', stream_timeout()),
            # `oslom_dir` unless the grid sets `oslom_undir: true`
            binary=None if self.params.get('oslom_undir') else DEFAULT_BINARY,
        )


# override the per-call OSLOM limit in seconds
TIMEOUT_ENV = 'COVERCHECKS_OSLOM_TIMEOUT'
# directory holding each consensus stream's examined ensembles
# and convergence report
RETAIN_ENV = 'COVERCHECKS_CONSENSUS_RETAIN'
# the limit in seconds
DEFAULT_STREAM_TIMEOUT = 5400


def stream_timeout() -> int:
    """Return the per-call OSLOM limit for a consensus stream or a diagnostics sweep, in seconds.

    The limit is read from :data:`TIMEOUT_ENV`, not the grid.
    """
    value = os.environ.get(TIMEOUT_ENV)
    return int(value) if value else DEFAULT_STREAM_TIMEOUT


def _consensus_oslom(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run one consensus-clustering stream with OSLOM as the base method.

    Consensus clustering follows Lancichinetti and Fortunato (2012). Each call is one independent
    stream, so a sweep puts the stream index in the grid and sets `n_seeds: 1`. The `n_runs` runs of
    an iteration go to a pool sized by `SLURM_CPUS_PER_TASK`, and the convergence report and examined
    ensembles are kept under :data:`RETAIN_ENV` when it is set.
    """
    detector = _OslomStreamDetector(params)
    retain_root = os.environ.get(RETAIN_ENV)
    retain_dir = None
    if retain_root:
        cell = params.get('combination_id') or (
            f'{params.get("graph_label", "graph")}_tau{params.get("tau", 0.5)}_r{params.get("n_runs", 8)}'
        )
        retain_dir = Path(retain_root) / f'{cell}_seed{seed}'
    kwargs: dict[str, Any] = {
        'n_runs': params.get('n_runs', 8),
        'tau': params.get('tau', 0.5),
        'max_iterations': params.get('max_iterations', 3),
        'seed_base': seed,
        'retain_dir': retain_dir,
    }
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cover, _ = consensus_cover(graph, detector, map_fn=pool.map, **kwargs)
        return cover

    cover, _ = consensus_cover(graph, detector, **kwargs)
    return cover


def _weights_mode(params: dict[str, Any]) -> dict[str, Any]:
    """Return `params` with `weights: none` unless it sets a weight mode."""
    return params if 'weights' in params else {**params, 'weights': 'none'}


def _leiden_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run Leiden (directed RB-configuration modularity at `resolution`)."""
    work, weight = detection_view(graph, _weights_mode(params))
    return dict(enumerate(_leiden(work, params.get('resolution', 1.0), seed, weight)))


def _ego_splitting_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run ego-splitting at one setting and seed."""
    work, weight = detection_view(graph, _weights_mode(params))
    return ego_split(
        work,
        local=params.get('local', 'components'),
        resolution=params.get('resolution', 1.0),
        min_community_size=params.get('min_community_size', 3),
        weight=weight,
        seed=seed,
    )


def _cd_dawn_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run CD-DAWN at one setting and seed."""
    work, weight = detection_view(graph, _weights_mode(params))
    kwargs = {key: params[key] for key in ('rho0', 'theta0') if key in params}
    return cd_dawn(work, weight=weight, seed=seed, **kwargs)


# CPMd's k_rule
NO_GIANT = 'no-giant'


def _cpmd_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run directed clique percolation at one setting: `k_rule: fixed` at clique size `k`, or `k_rule: no-giant`.

    Deterministic, so `seed` is unused. The graph is read as loaded, not through `detection_view`, so that
    every k of a sweep reuses the directed cliques cached on it.
    """
    del seed
    if params.get('k_rule', 'fixed') == NO_GIANT:
        return cpmd_no_giant(graph)
    return cpmd(graph, int(params['k']))


def _link_communities_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run LinkCommunities at one setting: `cut: relative` at `factor`, or `cut: density` or `cut: height` at `height`.

    A relative cut at factor 1 is the density cut. Deterministic, so `seed` is unused. The graph is read as loaded,
    not through `detection_view`, so that every cut of a sweep reuses the dendrogram cached on it.
    """
    del seed
    cut = params.get('cut', DENSITY)
    return link_communities(
        graph,
        cut=cut,
        height=float(params['height']) if cut == HEIGHT else None,
        factor=float(params['factor']) if cut == RELATIVE else None,
        dirweight=float(params.get('dirweight', DEFAULT_DIRWEIGHT)),
    )


# CoDA's k_rules
CODA_FIXED, CODA_RELATIVE, CODA_HELDOUT = 'fixed', 'relative', 'heldout'


def _coda_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run CoDA at one setting and seed, on one thread: `k_rule: fixed` at `k`, `relative` at `divisor`, or `heldout`.

    Unweighted, so the graph is read as loaded. The result row carries the K fitted on each seed as `coda_k_*`, and
    an unknown `k_rule` raises ValueError.
    """
    rule = params.get('k_rule', CODA_FIXED)
    if rule == CODA_HELDOUT:
        return coda(graph, None, seed=seed, select=STOCK_SELECTION_KS)
    if rule == CODA_RELATIVE:
        return coda(graph, relative_k(graph.number_of_nodes(), float(params['divisor'])), seed=seed)
    if rule == CODA_FIXED:
        return coda(graph, int(params.get('k', DEFAULT_K)), seed=seed)
    msg = f'unknown CoDA k_rule {rule!r}'
    raise ValueError(msg)


def _infomap_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run Infomap at one Markov time, trial count, and seed.

    Read through `detection_view` like Leiden, unweighted unless a weight mode is set. `to_nodes` and
    `recorded_teleportation` are off unless a config sets them.
    """
    work, weight = detection_view(graph, _weights_mode(params))
    return infomap_partition(
        work,
        markov_time=float(params.get('markov_time', DEFAULT_MARKOV_TIME)),
        num_trials=int(params.get('num_trials', DEFAULT_TRIALS)),
        seed=seed,
        weight=weight,
        to_nodes=bool(params.get('to_nodes', False)),
        recorded_teleportation=bool(params.get('recorded_teleportation', False)),
    )


def _dcsbm_detector(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    seed: int,
) -> dict[int, list[Any]]:
    """Run the degree-corrected SBM flat or nested by `model`, at one seed.

    Read through `detection_view` like Leiden and Infomap. A weighted view or a missing `model` raises ValueError.
    The result row carries each fit's description length and time as `dcsbm_dl_*` and `dcsbm_seconds_*`.
    """
    work, weight = detection_view(graph, _weights_mode(params))
    if weight is not None:
        msg = f'the DC-SBM control is fitted unweighted. This combination asks for weights {params.get("weights")!r}'
        raise ValueError(msg)
    if 'model' not in params:
        msg = 'the DC-SBM needs a model: flat or nested'
        raise ValueError(msg)
    return dcsbm_partition(work, model=params['model'], seed=seed)


DETECTORS: dict[str, Detector] = {
    'oslom': _oslom_detector,
    'consensus': _consensus_oslom,
    'leiden': _leiden_detector,
    'ego_splitting': _ego_splitting_detector,
    'cd_dawn': _cd_dawn_detector,
    'cpmd': _cpmd_detector,
    'link_communities': _link_communities_detector,
    'coda': _coda_detector,
    'infomap': _infomap_detector,
    'dcsbm': _dcsbm_detector,
}


def run_parameter_set(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    method: str,
    n_seeds: int,
    random_seed_base: int = 42,
    stability_metrics: Sequence[str] = STABILITY_METRICS,
    ground_truth: dict[int, list[Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one parameter combination with `method`, in `score_parameter_set`'s shape.

    Arguments:
        graph: The graph to run against
        params: The combination, including `graph_label`, echoed onto the result row
        method: Key into :data:`DETECTORS`, or `'slpa'` for :func:`coverchecks.scoring.score_parameter_set`
        n_seeds: Seeds to run for stability
        random_seed_base: First seed, so that run `i` uses `random_seed_base + i`
        stability_metrics: Run-to-run measures to compute, or `()` to skip their O(n_seeds^2) comparisons
        ground_truth: Reference cover for accuracy scoring, or None

    Returns:
        A result row with the same keys as :func:`coverchecks.scoring.score_parameter_set`

    Raises:
        ValueError: if `n_seeds` is below 1 or `method` is unknown

    """
    if n_seeds < 1:
        msg = f'n_seeds must be at least 1, got {n_seeds}'
        raise ValueError(msg)
    if method == 'slpa':
        return score_parameter_set(
            graph,
            params,
            n_seeds=n_seeds,
            random_seed_base=random_seed_base,
            stability_metrics=stability_metrics,
            ground_truth=ground_truth,
        )
    if method not in DETECTORS:
        msg = f'unknown method {method!r}. Valid: {sorted([*DETECTORS, "slpa"])}'
        raise ValueError(msg)
    detector = DETECTORS[method]

    communities_list: list[dict[Any, list[int]]] = []
    overlap_percentages: list[float] = []
    ov_modularities: list[float | None] = []
    dq_modularities: list[float | None] = []
    lq_modularities: list[float | None] = []
    gt_f1s: list[float] = []
    gt_omegas: list[float] = []
    gt_onmis: list[float] = []
    gt_scored: list[dict[str, Any]] = []
    shape_runs: list[dict[str, float]] = []
    per_seed_measures: list[dict[str, float]] = []
    # numeric `notes` attached by a method to its cover
    # one value per seed (e.g. CoDA's K)
    notes: dict[str, list[float]] = {}

    # score against the full node set
    gt_nodes = sorted(graph.nodes()) if ground_truth else None

    detector_params = flatten_arms(params)
    for offset in range(n_seeds):
        communities = detector(graph, detector_params, random_seed_base + offset)
        for key, value in getattr(communities, 'notes', {}).items():
            notes.setdefault(key, []).append(float(value))
        shape_runs.append(cover_shape(communities, 'detected'))
        per_seed_measures.append(cover_measures(graph, communities))

        node_to_comms = comms_dict_to_nodes(communities)
        communities_list.append(node_to_comms)

        overlapping = sum(1 for comms in node_to_comms.values() if len(comms) > 1)
        overlap_percentages.append(
            overlapping / len(node_to_comms) * 100 if node_to_comms else 0.0,
        )

        ov_modularities.append(modularity_ov(graph, communities))
        directed = isinstance(graph, nx.DiGraph)
        dq_modularities.append(directed_modularity(graph, communities) if directed else None)
        lq_modularities.append(linkrank_modularity(graph, communities) if directed else None)

        if ground_truth is not None:
            scored = _score_against_reference(communities, ground_truth, gt_nodes)
            gt_f1s.append(scored['f1'])
            gt_omegas.append(scored['omega'])
            gt_onmis.append(scored['onmi'])
            gt_scored.append(scored)

    stability = stability_summary(communities_list, stability_metrics)
    stats = cluster_stats(graph, nodes_to_comms_dict(communities_list[0]))
    accuracy = (
        {
            **_summarize(gt_f1s, 'gt_f1'),
            **_summarize(gt_omegas, 'gt_omega'),
            **_summarize(gt_onmis, 'gt_onmi'),
        }
        if ground_truth is not None
        else {}
    )

    # both the flattened settings and the bundles
    echoed = {key: value for key, value in detector_params.items() if key != 'combination_id'}
    return {
        'method': method,
        **echoed,
        'n_seeds': n_seeds,
        'overlap_mean': float(sum(overlap_percentages) / len(overlap_percentages)),
        'overlap_std': float(_pstdev(overlap_percentages)),
        **_summarize(ov_modularities, 'ov_modularity'),
        **_summarize(dq_modularities, 'dq_modularity'),
        **_summarize(lq_modularities, 'lq_modularity'),
        **stability,
        **accuracy,
        **reference_sampling_note(gt_scored),
        **_shape_summary(shape_runs, ground_truth),
        **stats,
        **summarize_measures(per_seed_measures),
        **{
            f'{key}_{name}': float(fn(values))
            for key, values in notes.items()
            for name, fn in (('min', min), ('max', max), ('mean', lambda v: sum(v) / len(v)))
        },
        'communities_list': communities_list,
    }


def _pstdev(values: list[float]) -> float:
    """Return the population standard deviation, matching numpy's `ddof=0` in the SLPA path."""
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
