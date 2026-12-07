"""Module to score one parameter combination across its seeds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np

from coverchecks.diagnostics import (
    MOMENTS_COST_LIMIT,
    OMEGA_BUDGET_GIB,
    OMEGA_SAMPLE_SEED,
    OMEGA_SAMPLES,
    battery_shape,
    moments_cost,
    omega_cost_gib,
)
from coverchecks.methods.slpa import slpa
from coverchecks.metrics.adjusted_rand_index import ari_ov
from coverchecks.metrics.average_best_match_f1 import average_f1
from coverchecks.metrics.cluster_stats import cluster_stats, cover_shape
from coverchecks.metrics.covers import comms_dict_to_nodes, node_universe, nodes_to_comms_dict
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.omega_index import omega_index, omega_index_by_moments, omega_index_sampled
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi
from coverchecks.metrics.stability import pairwise_agreements, pairwise_stability, seed_agreement_interval
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo
from coverchecks.weights import has_weights, weight_view

# stability metrics computed by `stability_summary`
STABILITY_METRICS = ('omega', 'onmi', 'onmi_max', 'ari')

# default stability metrics
DEFAULT_STABILITY_METRICS = ('omega', 'onmi', 'ari')

# overlap-aware pairwise measures
_PAIRWISE_STABILITY = ('omega', 'onmi', 'onmi_max')


def _score_against_reference(
    detected: Mapping[Any, Sequence[Any]],
    reference: Mapping[Any, Sequence[Any]],
    nodes: list[Any] | None,
) -> dict[str, float]:
    """Score one detected cover against a reference cover.

    NMI is NMI_max (McDaid et al. 2013). Above :data:`coverchecks.diagnostics.OMEGA_BUDGET_GIB`,
    Omega is computed exactly by :func:`~coverchecks.metrics.omega_index.omega_index_by_moments` where
    :func:`~coverchecks.diagnostics.moments_cost` allows, and beyond
    :data:`~coverchecks.diagnostics.MOMENTS_COST_LIMIT` it is estimated from
    :data:`~coverchecks.diagnostics.OMEGA_SAMPLES` pairs, with a standard deviation of about 0.001.

    Arguments:
        detected: Cover produced by the algorithm.
        reference: Reference cover.
        nodes: Node universe, normally every node in the graph.

    Returns:
        Dict with 'f1', 'omega', and 'onmi', with 'omega_sampled' and 'omega_moments' (how Omega was computed
        above the budget) and 'omega_estimate_gib' (the estimated cost of enumeration).

    """
    _, estimate = omega_cost_gib([detected, reference])
    over = estimate > OMEGA_BUDGET_GIB
    moments = over and moments_cost([detected, reference]) <= MOMENTS_COST_LIMIT
    sampled = over and not moments
    if moments:
        omega = omega_index_by_moments(detected, reference, nodes)
    elif sampled:
        omega = omega_index_sampled(
            detected, reference, nodes=nodes, samples=OMEGA_SAMPLES, seed=OMEGA_SAMPLE_SEED
        ).omega
    else:
        omega = omega_index(detected, reference, nodes=nodes)
    return {
        'f1': average_f1(detected, reference)['average_f1'],
        'omega': omega,
        'onmi': overlapping_nmi(detected, reference, variant='max', nodes=nodes),
        'omega_sampled': sampled,
        'omega_moments': moments,
        'omega_estimate_gib': estimate,
    }


def reference_sampling_note(scored: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return the columns of the scored results that indicate partial estimation.

    The estimate stays in `gt_omega_*`, read by the selection protocols, and is flagged by these
    columns, added only when at least one seed was scored past the budget.

    Arguments:
        scored: one :func:`_score_against_reference` result per seed.

    Returns:
        `gt_omega_moments_seeds` or `gt_omega_sampled_seeds`, with the provenance of the estimate, or an
        empty dict.

    """
    count = sum(1 for s in scored if s['omega_sampled'])
    exact = sum(1 for s in scored if s.get('omega_moments'))
    note: dict[str, Any] = {}
    if exact:
        # exact, and recorded
        note |= {
            'gt_omega_moments_seeds': exact,
            'gt_omega_estimate_gib': round(max(s['omega_estimate_gib'] for s in scored), 1),
        }
    if count:
        note |= {
            'gt_omega_sampled_seeds': count,
            'gt_omega_estimate_gib': round(max(s['omega_estimate_gib'] for s in scored), 1),
            'omega_budget_gib': OMEGA_BUDGET_GIB,
            'omega_samples': OMEGA_SAMPLES,
            'omega_sample_seed': OMEGA_SAMPLE_SEED,
        }
    return note


def _moments_omega_stability(covers: list[dict[Any, list[Any]]], pairs: int, estimate: float) -> dict[str, Any]:
    """Compute seed-to-seed Omega exactly by binomial moments, where enumeration is over the budget.

    The columns and values are the exact path's, to the last bit, with `omega_method` added and no
    `omega_sampled` flag.
    """
    nodes = node_universe(*covers)
    indices = list(combinations(range(len(covers)), 2))
    summary = seed_agreement_interval(
        [(i, j, omega_index_by_moments(covers[i], covers[j], nodes)) for i, j in indices], len(covers)
    )
    return {
        'omega_mean': summary.mean,
        'omega_min': summary.minimum,
        'omega_max': summary.maximum,
        'omega_se': _or_nan(summary.jackknife_se),
        'omega_boot_low': _or_nan(summary.low),
        'omega_boot_high': _or_nan(summary.high),
        'omega_method': 'moments',
        'omega_pairs': pairs,
        'omega_estimate_gib': round(estimate, 1),
    }


def _sampled_omega_stability(covers: list[dict[Any, list[Any]]], pairs: int, estimate: float) -> dict[str, Any]:
    """Estimate seed-to-seed Omega by sampling pairs, under the exact index's column names, flagged.

    Unlike `coverchecks.diagnostics.stability_or_reason`, it writes the estimate under `omega_*` and
    marks the row with `omega_sampled`, so that a protocol selecting on `omega_mean` still sees the
    degenerate settings. The node universe is the union over all the covers, as in the exact path.

    Arguments:
        covers: one cover per seed, community -> members.
        pairs: the worst cover's co-occurring pair count.
        estimate: the exact index's estimated peak, in GiB.

    Returns:
        The `omega_*` keys of the exact path, and the provenance of the estimate.

    """
    nodes = node_universe(*covers)
    indices = list(combinations(range(len(covers)), 2))
    sampled = [
        omega_index_sampled(covers[i], covers[j], nodes=nodes, samples=OMEGA_SAMPLES, seed=OMEGA_SAMPLE_SEED)
        for i, j in indices
    ]
    summary = seed_agreement_interval(
        [(i, j, s.omega) for (i, j), s in zip(indices, sampled, strict=True)], len(covers)
    )
    return {
        'omega_mean': summary.mean,
        'omega_min': summary.minimum,
        'omega_max': summary.maximum,
        'omega_se': _or_nan(summary.jackknife_se),
        'omega_boot_low': _or_nan(summary.low),
        'omega_boot_high': _or_nan(summary.high),
        'omega_sampled': True,
        # the outermost per-pair sampling bounds, as in `stability_or_reason`, which span the seed spread
        # the estimate's own precision is `omega_min - omega_sampled_low`
        'omega_sampled_low': min(s.low for s in sampled),
        'omega_sampled_high': max(s.high for s in sampled),
        'omega_pairs': pairs,
        'omega_estimate_gib': round(estimate, 1),
        'omega_budget_gib': OMEGA_BUDGET_GIB,
        'omega_samples': OMEGA_SAMPLES,
        'omega_sample_seed': OMEGA_SAMPLE_SEED,
    }


def stability_summary(
    communities_list: list[dict[Any, list[int]]],
    stability_metrics: Sequence[str],
) -> dict[str, float]:
    """Measure run-to-run agreement between seeds for the requested metrics.

    Omega past the memory budget is computed exactly by binomial moments (:func:`_moments_omega_stability`), and
    sampled (:func:`_sampled_omega_stability`) only beyond their cost limit. The NMI variants are always exact.

    Arguments:
        communities_list: one cover per seed, each as node -> the communities holding it.
        stability_metrics: names from `STABILITY_METRICS`.

    Returns:
        `<metric>_mean` and `<metric>_min` for each metric requested, both 1.0 for a single cover. Over two or
        more seeds, each of `omega`, `onmi`, and `onmi_max` also gives `<metric>_max`, the jackknife standard
        error `<metric>_se`, and the bounds `<metric>_boot_low` and `<metric>_boot_high` of a 95 percent
        seed-bootstrap interval, the last three NaN below three seeds. Omega past the memory budget also gives
        the provenance of its value (`omega_method` or `omega_sampled`, `omega_pairs`, and others).

    Raises:
        ValueError: if a requested metric is not in `STABILITY_METRICS`, or if `ari` is requested and the
            seeds' covers do not all place the same nodes.

    """
    stability: dict[str, float] = {}
    if 'ari' in stability_metrics:
        ari_min, ari_mean = ari_ov(communities_list)
        stability['ari_mean'], stability['ari_min'] = ari_mean, ari_min
    unknown = set(stability_metrics) - set(STABILITY_METRICS)
    if unknown:
        msg = f'unknown stability metrics {sorted(unknown)}. Valid: {list(STABILITY_METRICS)}'
        raise ValueError(msg)
    wanted = [name for name in _PAIRWISE_STABILITY if name in stability_metrics]
    if wanted:
        covers = [nodes_to_comms_dict(nc) for nc in communities_list]
        for name in wanted:
            if len(covers) < 2:  # noqa: PLR2004
                low, mean = pairwise_stability(covers, metric=name)
                stability[f'{name}_mean'], stability[f'{name}_min'] = mean, low
                continue
            if name == 'omega':
                pairs, estimate = omega_cost_gib(covers)
                if estimate > OMEGA_BUDGET_GIB and moments_cost(covers) <= MOMENTS_COST_LIMIT:
                    stability.update(_moments_omega_stability(covers, pairs, estimate))
                    continue
                if estimate > OMEGA_BUDGET_GIB:
                    stability.update(_sampled_omega_stability(covers, pairs, estimate))
                    continue
            # every pair, with the seed-level spread beside `_mean` and `_min`
            summary = seed_agreement_interval(pairwise_agreements(covers, name), len(covers))
            stability[f'{name}_mean'], stability[f'{name}_min'] = summary.mean, summary.minimum
            stability[f'{name}_max'] = summary.maximum
            stability[f'{name}_se'] = _or_nan(summary.jackknife_se)
            stability[f'{name}_boot_low'] = _or_nan(summary.low)
            stability[f'{name}_boot_high'] = _or_nan(summary.high)
    return stability


def _or_nan(value: float | None) -> float:
    """Write an undefined figure as NaN, so a CSV column stays numeric."""
    return float('nan') if value is None else value


# a grid key ending in this carries a bundle of settings that move together
# the grid crosses bundles, never the settings
ARM_SUFFIX = '_arm'


def flatten_arms(params: dict[str, Any]) -> dict[str, Any]:
    """Merge every `*_arm` bundle into the parameters of a method.

    The bundles themselves are kept, so that a row still records its configuration.

    Arguments:
        params: one grid combination.

    Returns:
        A copy with each bundle's keys at the top level. `target_size_range` inside a bundle is
        restored to the tuple expected by SLPA, like a top-level value in the grid.

    Raises:
        ValueError: if a bundle sets a key also set by the top level or another bundle.

    """
    flat = dict(params)
    claimed: dict[str, str] = {}
    for key, bundle in params.items():
        if not (key.endswith(ARM_SUFFIX) and isinstance(bundle, dict)):
            continue
        for name, value in bundle.items():
            if name in params or name in claimed:
                owner = claimed.get(name, 'the top level')
                msg = f'{key} sets {name!r}, and {owner} also sets it'
                raise ValueError(msg)
            claimed[name] = key
            flat[name] = tuple(value) if name == 'target_size_range' and isinstance(value, list) else value
    return flat


def detection_view(
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
) -> tuple[nx.Graph | nx.DiGraph, str | None]:
    """Return the graph run by a method under the combination's weight mode, and its attribute.

    The `weights` key selects one of :data:`coverchecks.weights.WEIGHT_MODES`, with `weights_seed`
    fixing a permutation. Without it, the graph is returned unchanged with `params.get('weight')`.
    Only the method sees the view, and every measure is scored on the graph as loaded.
    """
    if 'weights' not in params:
        return graph, params.get('weight')
    return weight_view(graph, params['weights'], params.get('weights_seed'))


def cover_measures(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> dict[str, float]:
    """Return a seed's reference-free diagnostic columns beyond Q_ov/DQ/LQ.

    The shape columns of :func:`coverchecks.diagnostics.battery_shape` under a `shape_` prefix, and Q_dwo
    as `dwo_modularity`, with every edge at weight 1, and as `dwo_modularity_w`, on the graph's own
    weights where it has any.
    """
    measures = {f'shape_{key}': value for key, value in battery_shape(graph, cover).items()}
    measures['dwo_modularity'] = modularity_dwo(graph, cover, weight=None)
    if has_weights(graph):
        measures['dwo_modularity_w'] = modularity_dwo(graph, cover, weight='weight')
    return measures


def summarize_measures(per_seed: list[dict[str, float]]) -> dict[str, float]:
    """Average per-seed measures, with their population standard deviation, key by key."""
    if not per_seed:
        return {}
    summary: dict[str, float] = {}
    for key in per_seed[0]:
        values = np.array([record[key] for record in per_seed], dtype=float)
        summary[f'{key}_mean'] = float(values.mean())
        summary[f'{key}_std'] = float(values.std())
    return summary


def _shape_summary(
    shape_runs: list[dict[str, float]],
    ground_truth: dict[int, list[Any]] | None,
) -> dict[str, float]:
    """Average the per-seed cover shapes and attach the reference's shape for comparison.

    With a reference, it adds `size_ratio_detected_over_gt` and `overlap_ratio_detected_over_gt`.
    """
    shape = {k: float(np.mean([r[k] for r in shape_runs])) for k in shape_runs[0]}
    if ground_truth is None:
        return shape

    shape.update(cover_shape(ground_truth, 'gt'))
    if shape['gt_avg_size']:
        shape['size_ratio_detected_over_gt'] = shape['detected_avg_size'] / shape['gt_avg_size']
    if shape['gt_overlap_pct']:
        shape['overlap_ratio_detected_over_gt'] = shape['detected_overlap_pct'] / shape['gt_overlap_pct']
    return shape


def _summarize(values: Sequence[float | None], prefix: str) -> dict[str, float]:
    """Summarize a per-seed metric series, dropping the None entries of an undefined metric.

    It returns `<prefix>_mean`, `_std`, `_var`, and `_max`, the Max/Ave/Var triple of Li (2019) and
    the standard deviation, all zero where no value is defined.
    """
    vals = [v for v in values if v is not None]
    if not vals:
        return dict.fromkeys((f'{prefix}_mean', f'{prefix}_std', f'{prefix}_var', f'{prefix}_max'), 0.0)
    return {
        f'{prefix}_mean': float(np.mean(vals)),
        f'{prefix}_std': float(np.std(vals)),
        f'{prefix}_var': float(np.var(vals)),
        f'{prefix}_max': float(np.max(vals)),
    }


def score_parameter_set(  # noqa: PLR0913, PLR0915
    graph: nx.Graph | nx.DiGraph,
    params: dict[str, Any],
    n_seeds: int,
    random_seed_base: int = 42,
    stability_metrics: Sequence[str] = DEFAULT_STABILITY_METRICS,
    ground_truth: dict[int, list[Any]] | None = None,
) -> dict[str, Any]:
    """Test a single parameter combination for SLPA.

    Arguments:
        graph: the graph used to score every measure.
        params: one grid combination, with `graph_label`, `threshold`, `max_iterations`, and
            optionally the size settings.
        n_seeds: number of seeds to run.
        random_seed_base: the first run's seed, the others following it.
        ground_truth: reference cover to score accuracy against, as community ID -> node IDs.
            When given, the row carries `gt_f1`, `gt_omega`, and `gt_onmi` summaries, and when
            None those keys are absent rather than zero.
        stability_metrics: run-to-run stability measures, any of :data:`STABILITY_METRICS`, or
            ``()`` for none. They cost O(n_seeds^2) pairwise comparisons, and ONMI also
            O(|communities|^2) set intersections per pair.

    Returns:
        The result row, omitting rather than zeroing a stability measure not requested.

    """
    unknown = set(stability_metrics) - set(STABILITY_METRICS)
    if unknown:
        msg = f'unknown stability metrics {sorted(unknown)}. Valid: {list(STABILITY_METRICS)}'
        raise ValueError(msg)
    bundles = {key: value for key, value in params.items() if key.endswith(ARM_SUFFIX) and isinstance(value, dict)}
    params = flatten_arms(params)

    g_label = params['graph_label']
    threshold = params['threshold']
    max_iter = params['max_iterations']

    min_community_size = params.get('min_community_size', 6)
    max_community_size = params.get('max_community_size', 200)
    target_size_range = params.get('target_size_range', (12, 100))
    use_dlpa_weights = params.get('use_dlpa_weights', False)
    # SLPA reads any `weight` attribute it finds, so an unweighted configuration needs a stripped view
    # the measures are scored on `graph`, not on the view
    detect_graph, _ = detection_view(graph, params)
    per_seed_measures: list[dict[str, float]] = []

    communities_list = []
    overlap_percentages = []
    ov_modularities = []
    dq_modularities = []
    lq_modularities = []
    gt_f1s: list[float] = []
    gt_omegas: list[float] = []
    gt_onmis: list[float] = []
    gt_scored: list[dict[str, Any]] = []
    # scored against every node of the graph
    # a node left unplaced counts as wrong
    gt_nodes = sorted(graph.nodes()) if ground_truth else None
    # the cover's shape before and after size post-processing
    shape_runs: list[dict[str, float]] = []

    for seed in range(n_seeds):
        diagnostics: dict[str, float] = {}
        communities = slpa(
            detect_graph,
            max_iterations=max_iter,
            threshold=threshold,
            min_community_size=min_community_size,
            max_community_size=max_community_size,
            target_size_range=target_size_range,
            random_seed=random_seed_base + seed,
            use_dlpa_weights=use_dlpa_weights,
            # the published grouping rules
            grouping=params.get('grouping', 'label'),
            drop_nested=params.get('drop_nested', False),
            diagnostics=diagnostics,
        )
        shape_runs.append({**diagnostics, **cover_shape(communities, 'detected')})
        per_seed_measures.append(cover_measures(graph, communities))

        node_to_comms = comms_dict_to_nodes(communities)

        communities_list.append(node_to_comms)

        overlapping_nodes = sum(1 for comms in node_to_comms.values() if len(comms) > 1)
        overlap_pct = overlapping_nodes / len(node_to_comms) * 100 if node_to_comms else 0.0
        overlap_percentages.append(overlap_pct)

        mov = modularity_ov(graph, communities)
        dqm = directed_modularity(graph, communities) if isinstance(graph, nx.DiGraph) else None
        lqm = linkrank_modularity(graph, communities) if isinstance(graph, nx.DiGraph) else None
        ov_modularities.append(mov)
        dq_modularities.append(dqm)
        lq_modularities.append(lqm)

        if ground_truth is not None:
            scored = _score_against_reference(communities, ground_truth, gt_nodes)
            gt_f1s.append(scored['f1'])
            gt_omegas.append(scored['omega'])
            gt_onmis.append(scored['onmi'])
            gt_scored.append(scored)

    stability = stability_summary(communities_list, stability_metrics)

    # structural statistics of the first seed's cover
    representative_communities = communities_list[0]
    communities_dict = nodes_to_comms_dict(representative_communities)
    stats = cluster_stats(graph, communities_dict)

    accuracy = (
        {
            **_summarize(gt_f1s, 'gt_f1'),
            **_summarize(gt_omegas, 'gt_omega'),
            **_summarize(gt_onmis, 'gt_onmi'),
        }
        if ground_truth is not None
        else {}
    )

    shape = _shape_summary(shape_runs, ground_truth)

    return {
        'graph_label': g_label,
        # --- input parameters, echoed so the tested configuration can be recovered
        'threshold': threshold,
        'max_iterations': max_iter,
        'min_community_size': min_community_size,
        'max_community_size': max_community_size,
        'target_size_range': target_size_range,
        'use_dlpa_weights': use_dlpa_weights,
        **{key: params[key] for key in ('weights', 'weights_seed', 'grouping', 'drop_nested') if key in params},
        # the bundles as given, so a row can be matched to its grid entry
        **bundles,
        'n_seeds': n_seeds,
        # --- results
        'overlap_mean': float(np.mean(overlap_percentages)),
        'overlap_std': float(np.std(overlap_percentages)),
        # Q_ov, DQ, and LQ, each as _mean, _std, _var, and _max over the seeds
        **_summarize(ov_modularities, 'ov_modularity'),
        **_summarize(dq_modularities, 'dq_modularity'),
        **_summarize(lq_modularities, 'lq_modularity'),
        **stability,
        **accuracy,
        **reference_sampling_note(gt_scored),
        **shape,
        # after `shape`, so `detected_avg_size` is the first seed's cover's (`cluster_stats`), not the mean over seeds
        **stats,
        **summarize_measures(per_seed_measures),
        'communities_list': communities_list,
    }
