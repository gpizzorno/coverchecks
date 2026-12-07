"""Module implementing the reference-free diagnostics."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any, cast

import networkx as nx

from coverchecks.hubs import distinct_degree, highest_degree
from coverchecks.methods.cd_dawn import cd_dawn
from coverchecks.methods.ego_splitting import ego_split
from coverchecks.methods.oslom import oslom
from coverchecks.methods.slpa import slpa
from coverchecks.metrics.covers import comms_dict_to_nodes, node_universe
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.omega_index import omega_index_by_moments, omega_index_sampled
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.stability import pairwise_agreements, seed_agreement_interval
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo
from coverchecks.weights import permute_weights, strip_weights  # noqa: F401

# communities at or below this size are counted as very small
DEBRIS_SIZE = 5
# the size floor of a substantive community
SIZE_FLOOR = 20
# the number of highest-degree nodes reporting placements
HUBS_REPORTED = 10

# memory per co-occurring pair, in bytes, of the `omega_index` counter
# the pair count is quadratic in the size of the largest community
OMEGA_BYTES_PER_PAIR = 154.9
# estimated peak memory, in GiB, above which Omega is not enumerated
# the estimate counts two covers, since `omega_index` holds both at once
OMEGA_BUDGET_GIB = 8.0

# pairs drawn when Omega is estimated instead of enumerated
# for a standard deviation of about 0.001
OMEGA_SAMPLES = 2_000_000

# fixes the draw
OMEGA_SAMPLE_SEED = 42

# above `OMEGA_BUDGET_GIB`, the `moments_cost` up to which Omega is exact by binomial moments
MOMENTS_COST_LIMIT = 5_000_000

# the SLPA thresholds
SLPA_THRESHOLDS = (0.1, 0.15, 0.2)
SLPA_ITERATIONS = 50


def describe_cover(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> dict[str, float]:
    """Return the shape diagnostics that need no reference cover, unrounded."""
    sizes = sorted((len(members) for members in cover.values()), reverse=True)
    placed = {node for members in cover.values() for node in members}
    node_to_comms = comms_dict_to_nodes(cover)
    memberships = [len(comms) for comms in node_to_comms.values()]
    return {
        'k': len(cover),
        'k_above_floor': sum(1 for size in sizes if size >= SIZE_FLOOR),
        'debris_pct': sum(1 for s in sizes if s <= DEBRIS_SIZE) / len(sizes) * 100 if sizes else 0.0,
        'coverage_pct': len(placed) / graph.number_of_nodes() * 100,
        'max_size': sizes[0] if sizes else 0,
        'median_size': sizes[len(sizes) // 2] if sizes else 0,
        'overlap_pct': sum(1 for m in memberships if m > 1) / len(memberships) * 100 if memberships else 0.0,
        'memberships_per_node': sum(memberships) / len(memberships) if memberships else 0.0,
    }


# a community holding more than this share of the graph does not resolve it
GIANT_SHARE = 0.5


def resolution(cover: Mapping[Any, Sequence[Any]], n_nodes: int) -> dict[str, float]:
    """Return the extent to which a cover resolves the graph into substantive communities.

    The three quantities are low both for very small communities and for one giant community:

    * ``substantive_per_kn``, the communities of at least :data:`SIZE_FLOOR` members, with no upper cap,
      per 1,000 nodes;
    * ``resolved_fraction``, the share of nodes in at least one resolved community, one of at least
      :data:`SIZE_FLOOR` members and at most :data:`GIANT_SHARE` of the graph;
    * ``effective_resolution_per_kn``, ``exp`` of the Shannon entropy of the memberships over the resolved
      communities and one pooled class of the nodes in none of them, per 1,000 nodes.

    Arguments:
        cover: community -> members.
        n_nodes: nodes in the graph, placed or not.

    Returns:
        The three quantities.

    """
    import math  # noqa: PLC0415

    sizes = {community: len(members) for community, members in cover.items()}
    resolved = {c for c, size in sizes.items() if SIZE_FLOOR <= size <= GIANT_SHARE * n_nodes}
    in_resolved = {node for c in resolved for node in cover[c]}
    weights = [sizes[c] for c in resolved] + ([n_nodes - len(in_resolved)] if len(in_resolved) < n_nodes else [])
    total = sum(weights)
    entropy = -sum(w / total * math.log(w / total) for w in weights if w) if total else 0.0
    return {
        'substantive_per_kn': 1000.0 * sum(1 for size in sizes.values() if size >= SIZE_FLOOR) / n_nodes,
        'resolved_fraction': len(in_resolved) / n_nodes,
        'effective_resolution_per_kn': 1000.0 * math.exp(entropy) / n_nodes,
    }


def battery_shape(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> dict[str, float]:
    """Return the shape columns of the reference-free diagnostics, unrounded.

    Returns:
        ``k``, ``k_above_floor`` (communities of at least :data:`SIZE_FLOOR`), ``debris_pct`` (share
        of communities of at most :data:`DEBRIS_SIZE`), ``coverage_pct``, ``median_size``,
        ``largest_share`` (largest community over the graph's nodes), ``overlap_pct``, and
        ``memberships_per_node``, all as floats.

    """
    sizes = sorted((len(members) for members in cover.values()), reverse=True)
    memberships = [len(c) for c in comms_dict_to_nodes(cover).values()]
    n_nodes = graph.number_of_nodes()
    return {
        'k': float(len(sizes)),
        'k_above_floor': float(sum(1 for size in sizes if size >= SIZE_FLOOR)),
        'debris_pct': 100.0 * sum(1 for size in sizes if size <= DEBRIS_SIZE) / len(sizes) if sizes else 0.0,
        'coverage_pct': 100.0 * len(memberships) / n_nodes if n_nodes else 0.0,
        'median_size': float(sizes[len(sizes) // 2]) if sizes else 0.0,
        'largest_share': sizes[0] / n_nodes if sizes and n_nodes else 0.0,
        'overlap_pct': 100.0 * sum(1 for m in memberships if m > 1) / len(memberships) if memberships else 0.0,
        'memberships_per_node': sum(memberships) / len(memberships) if memberships else 0.0,
    }


def hub_placement(graph: nx.Graph | nx.DiGraph, cover: Mapping[Any, Sequence[Any]]) -> dict[str, Any]:
    """Report the placements of the highest-degree nodes."""
    node_to_comms = comms_dict_to_nodes(cover)
    sizes = {label: len(members) for label, members in cover.items()}
    # ranked by distinct neighbours, so a reciprocated pair counts only once
    hubs = highest_degree(graph, HUBS_REPORTED)
    rows = []
    for node in hubs:
        labels = node_to_comms.get(node, [])
        ranked = sorted(labels, key=lambda label: sizes[label], reverse=True)[:5]
        rows.append(
            {
                'node': str(node)[:40],
                'degree': distinct_degree(graph, node),
                'n_memberships': len(labels),
                'community_sizes': [sizes[label] for label in ranked],
                # the labels and sizes
                'community_ids': [str(label) for label in ranked],
            }
        )
    unplaced = sum(1 for node in hubs if not node_to_comms.get(node))
    return {'hubs': rows, 'unplaced_hubs': unplaced}


def omega_cost_gib(covers: Sequence[Mapping[Any, Sequence[Any]]]) -> tuple[int, float]:
    """Return the worst cover's co-occurring pair count and the cost of a single Omega call, in GiB.

    Arguments:
        covers: the covers to compute a stability figure over.

    Returns:
        The largest per-cover pair count, and the estimated peak memory in GiB.

    """
    pairs = max(
        (sum(len(m) * (len(m) - 1) // 2 for m in cover.values()) for cover in covers),
        default=0,
    )
    return pairs, 2 * pairs * OMEGA_BYTES_PER_PAIR / 1024**3


def moments_cost(covers: Sequence[Mapping[Any, Sequence[Any]]]) -> int:
    """Return the binomial moments' work on the costliest of the covers, the sum over its nodes of 4^memberships.

    It limits the work on any pair of the covers, since 2^(a + b) is at most the mean of 4^a and 4^b.
    """
    worst = 0
    for cover in covers:
        held: dict[Any, int] = {}
        for members in cover.values():
            for node in set(members):
                held[node] = held.get(node, 0) + 1
        worst = max(worst, sum(4**m for m in held.values()))
    return worst


def _agreement_record(
    pairs_by_metric: dict[str, list[tuple[int, int, float]]],
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Summarize each metric's pairs and keep the pairs themselves, keyed by the seeds compared.

    Beside `_mean` and `_min`, each metric gets `_max`, `_se` (leave-one-seed-out jackknife), and
    `_boot_low`/`_boot_high` (percentile bootstrap over seeds), all None below three seeds.

    Arguments:
        pairs_by_metric: metric name -> ``(i, j, value)`` over the same covers, i and j indexing
            `seeds`.
        seeds: the seed used to detect each cover, in cover order.

    Returns:
        The summary keys for every metric, and ``agreement_pairs``, one entry per pair of seeds.

    """
    record: dict[str, Any] = {}
    for name, pairs in pairs_by_metric.items():
        summary = seed_agreement_interval(pairs, len(seeds))
        record.update(
            {
                f'{name}_mean': summary.mean,
                f'{name}_min': summary.minimum,
                f'{name}_max': summary.maximum,
                f'{name}_se': summary.jackknife_se,
                f'{name}_boot_low': summary.low,
                f'{name}_boot_high': summary.high,
            }
        )
    first = next(iter(pairs_by_metric.values()), [])
    record['agreement_pairs'] = [
        {'seeds': [seeds[i], seeds[j]], **{name: pairs[k][2] for name, pairs in pairs_by_metric.items()}}
        for k, (i, j, _) in enumerate(first)
    ]
    return record


def stability_or_reason(
    covers: Sequence[Mapping[Any, Sequence[Any]]],
    budget_gib: float = OMEGA_BUDGET_GIB,
    omega_samples: int = OMEGA_SAMPLES,
    seeds: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Measure seed-to-seed agreement, or record why Omega was not computed exactly.

    Below `budget_gib` Omega is enumerated. Above it, Omega is computed exactly by binomial
    moments where :func:`moments_cost` allows, and otherwise estimated from sampled pairs. A sampled
    row carries `stability_skipped`, the pair count, and the memory estimate, and keeps the estimate
    under `omega_sampled_*`, never `omega_mean`.

    Arguments:
        covers: one cover per seed.
        budget_gib: estimated peak, in GiB, above which Omega is not enumerated.
        omega_samples: pairs drawn per pair of covers when Omega is estimated.
        seeds: the seed that produced each cover, by default its position.

    Returns:
        Either the stability keys, or `stability_skipped` with the numbers behind the decision.
        Both carry ``agreement_pairs``, and with two or more covers the interval keys of :func:`_agreement_record`.

    """
    seeds = tuple(range(len(covers))) if seeds is None else tuple(seeds)
    if len(seeds) != len(covers):
        msg = f'{len(seeds)} seeds for {len(covers)} covers'
        raise ValueError(msg)
    pairs, estimate = omega_cost_gib(covers)
    if len(covers) < 2:  # noqa: PLR2004
        # run agrees with itself: nothing to pair
        return {'omega_mean': 1.0, 'omega_min': 1.0, 'onmi_max_mean': 1.0, 'onmi_max_min': 1.0, 'agreement_pairs': []}
    onmi_pairs = pairwise_agreements(covers, 'onmi_max')
    if estimate > budget_gib and moments_cost(covers) <= MOMENTS_COST_LIMIT:
        # exact by binomial moments
        nodes = node_universe(*covers)
        indices = list(combinations(range(len(covers)), 2))
        exact = [(i, j, omega_index_by_moments(covers[i], covers[j], nodes)) for i, j in indices]
        return {
            **_agreement_record({'omega': exact, 'onmi_max': onmi_pairs}, seeds),
            'omega_method': 'moments',
            'omega_pairs': pairs,
            'omega_estimate_gib': round(estimate, 1),
        }
    if estimate > budget_gib:
        # NMI_max is O(k^2) in the number of communities
        # Omega is estimated from sampled pairs
        indices = list(combinations(range(len(covers)), 2))
        # every pair over every cover's nodes
        nodes = node_universe(*covers)
        sampled = [
            omega_index_sampled(covers[i], covers[j], nodes=nodes, samples=omega_samples, seed=OMEGA_SAMPLE_SEED)
            # the estimator takes community -> nodes
            for i, j in indices
        ]
        record = _agreement_record(
            {
                'omega_sampled': [(i, j, s.omega) for (i, j), s in zip(indices, sampled, strict=True)],
                'onmi_max': onmi_pairs,
            },
            seeds,
        )
        # `omega_sampled_low`/`_high` are the widest per-pair sampling bounds
        # the seed bootstrap is `omega_sampled_boot_low`/`_high`
        return {
            'stability_skipped': 'degenerate cover: Omega is quadratic in community size',
            'omega_pairs': pairs,
            'omega_estimate_gib': round(estimate, 1),
            'omega_budget_gib': budget_gib,
            **record,
            'omega_sampled_low': min(s.low for s in sampled),
            'omega_sampled_high': max(s.high for s in sampled),
            'omega_samples': omega_samples,
            'omega_sample_seed': OMEGA_SAMPLE_SEED,
        }
    # LFK's normalization does not reach zero for unrelated covers
    return _agreement_record(
        {'omega': pairwise_agreements(covers, 'omega'), 'onmi_max': onmi_pairs},
        seeds,
    )


def oslom_depth(runs: int | None, higher_runs: int | None = None) -> dict[str, int]:
    """Return OSLOM's `-r`/`-hr` as keyword arguments, empty for 10/50 and otherwise both.

    `runs` alone sets both, and `higher_runs` sets `-hr` apart from it.

    Raises:
        ValueError: if `higher_runs` is given without `runs`, which would leave `-r` implicit.

    """
    if runs is None:
        if higher_runs is not None:
            msg = 'oslom_higher_runs needs oslom_runs: give -r explicitly when -hr is set'
            raise ValueError(msg)
        return {}
    return {'runs': runs, 'higher_runs': runs if higher_runs is None else higher_runs}


def seed_quality(
    graph: nx.DiGraph, cover: Mapping[Any, Sequence[Any]], score_graph: nx.DiGraph | None = None
) -> dict[str, float]:
    """Score one cover, unrounded, on the four quality measures, and on Q_dwo with `score_graph`'s weights if given."""
    return {
        'ov_modularity': modularity_ov(graph, cover),
        'dq_modularity': directed_modularity(graph, cover),
        'lq_modularity': linkrank_modularity(graph, cover),
        'dwo_modularity': modularity_dwo(graph, cover, weight=None),
        **({} if score_graph is None else {'dwo_modularity_w': modularity_dwo(score_graph, cover, weight='weight')}),
    }


# the setting used by each gridless method through `detect_cover`
REALDATA_DEFAULTS: dict[str, dict[str, Any]] = {
    'ego_splitting': {'local': 'components', 'min_community_size': 3, 'resolution': 1.0},
    'cd_dawn': {'rho0': 0.3, 'theta0': 0.4},
}


def detect_cover(  # noqa: PLR0913
    graph: nx.DiGraph,
    method: str,
    threshold: float | None,
    seed: int,
    *,
    weighted: bool,
    oslom_runs: int | None = None,
    oslom_higher_runs: int | None = None,
    min_community_size: int = 1,
    slpa_grouping: str = 'label',
    slpa_drop_nested: bool = False,
    method_settings: dict[str, Any] | None = None,
    timeout: int = 5400,
) -> dict[Any, list[Any]]:
    """Run one method at one seed.

    `oslom_runs` sets OSLOM's `-r` and `-hr` together, None keeping its own 10/50, and
    `oslom_higher_runs` sets `-hr` apart from `-r`. `slpa_grouping` and `slpa_drop_nested` select
    SLPA's published post-processing rules. `ego_splitting` and `cd_dawn` run at
    :data:`REALDATA_DEFAULTS` overlaid with `method_settings`, and ignore `threshold`, needed by OSLOM
    and SLPA.
    """
    if method == 'oslom':
        extra: dict[str, Any] = oslom_depth(oslom_runs, oslom_higher_runs)
        return oslom(
            graph,
            weight='weight' if weighted else None,
            threshold=cast(float, threshold),
            seed=seed,
            min_community_size=min_community_size,
            timeout=timeout,
            **extra,
        )
    if method == 'ego_splitting':
        settings = {**REALDATA_DEFAULTS[method], **(method_settings or {})}
        return ego_split(
            graph,
            local=settings['local'],
            resolution=settings['resolution'],
            min_community_size=settings['min_community_size'],
            weight='weight' if weighted else None,
            seed=seed,
        )
    if method == 'cd_dawn':
        settings = {**REALDATA_DEFAULTS[method], **(method_settings or {})}
        return cd_dawn(
            graph, rho0=settings['rho0'], theta0=settings['theta0'], weight='weight' if weighted else None, seed=seed
        )
    if method != 'slpa':
        msg = f'unknown method {method!r}. Choose from oslom, slpa, ego_splitting, cd_dawn'
        raise ValueError(msg)
    # size post-processing is off
    return slpa(
        graph,
        max_iterations=SLPA_ITERATIONS,
        threshold=cast(float, threshold),
        min_community_size=None,
        max_community_size=None,
        target_size_range=None,
        grouping=slpa_grouping,
        drop_nested=slpa_drop_nested,
        random_seed=seed,
    )


def run_arm(  # noqa: PLR0913
    graph: nx.DiGraph,
    name: str,
    method: str,
    threshold: float | None,
    *,
    weighted: bool,
    seeds: tuple[int, ...],
    oslom_runs: int | None = None,
    oslom_higher_runs: int | None = None,
    slpa_grouping: str = 'label',
    slpa_drop_nested: bool = False,
    method_settings: dict[str, Any] | None = None,
    timeout: int = 5400,
    omega_budget_gib: float = OMEGA_BUDGET_GIB,
    score_graph: nx.DiGraph | None = None,
    keep_covers: Path | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one (graph, method, weight configuration, setting) across every seed.

    Q_dwo is recorded twice, as `dwo_modularity` on `graph` with every edge at weight 1, and as
    `dwo_modularity_w` on `score_graph` with its `weight` attribute. The dataset's weighted graph is
    passed as `score_graph` even for the unweighted configuration, so that both configurations are scored on one graph.

    Arguments:
        graph: the graph seen by the method, weighted or stripped, per the configuration.
        name: the dataset name, recorded on the row.
        method: one of :data:`METHODS`.
        threshold: the method's threshold, or None for the gridless methods.
        weighted: the weight configuration.
        seeds: one cover is detected per seed.
        oslom_runs: OSLOM's `-r`/`-hr`, or None for its own 10/50.
        oslom_higher_runs: OSLOM's `-hr` apart from `-r`.
        slpa_grouping: SLPA's grouping rule, `'label'` (the default) or `'components'` (as
            published).
        slpa_drop_nested: remove SLPA's nested communities after grouping, as published.
            Both SLPA fields are recorded only off their defaults.
        method_settings: the gridless methods' setting, recorded whenever given.
        timeout: seconds per OSLOM call.
        omega_budget_gib: see :func:`stability_or_reason`.
        score_graph: the dataset's weighted graph, for `dwo_modularity_w`, or None to omit it.
        keep_covers: a directory for every seed's cover, one file each, or None to keep none.
        provenance: extra fields for each cover file, such as the loader options.

    Returns:
        One result row. The modularity columns without a suffix score the first seed's cover, and
        `per_seed_quality` keeps every seed's, with `<measure>_mean` and `<measure>_std` over the
        seeds.

    """
    oslom_depth(oslom_runs, oslom_higher_runs)  # refuse an -hr without an -r before any work
    # WARNING: a colon in a dataset name is recorded as an underscore
    name = name.replace(':', '_')
    covers, shapes, quality, started = [], [], [], time.time()
    for seed in seeds:
        cover = detect_cover(
            graph,
            method,
            threshold,
            seed,
            weighted=weighted,
            oslom_runs=oslom_runs,
            oslom_higher_runs=oslom_higher_runs,
            slpa_grouping=slpa_grouping,
            slpa_drop_nested=slpa_drop_nested,
            method_settings=method_settings,
            timeout=timeout,
        )
        covers.append(cover)
        shapes.append(describe_cover(graph, cover))
        if keep_covers is not None:
            save_cover(
                keep_covers,
                cover,
                graph=name,
                method=method,
                arm='weighted' if weighted else 'unweighted',
                threshold=threshold,
                seed=seed,
                oslom_runs=oslom_runs,
                **({} if oslom_higher_runs is None else {'oslom_higher_runs': oslom_higher_runs}),
                **({} if slpa_grouping == 'label' else {'slpa_grouping': slpa_grouping}),
                **({} if not slpa_drop_nested else {'slpa_drop_nested': slpa_drop_nested}),
                **({} if method_settings is None else {'method_settings': method_settings}),
                **(provenance or {}),
            )
    for seed, cover in zip(seeds, covers, strict=True):
        quality.append({'seed': seed, **seed_quality(graph, cover, score_graph)})
    measures = [key for key in quality[0] if key != 'seed']

    stability = stability_or_reason(covers, budget_gib=omega_budget_gib, seeds=tuple(seeds))
    first = covers[0]
    # unrounded, since the emitters round for display
    mean = {key: sum(s[key] for s in shapes) / len(shapes) for key in shapes[0]}
    return {
        'graph': name,
        'method': method,
        'arm': 'weighted' if weighted else 'unweighted',
        'threshold': threshold,
        'n_seeds': len(seeds),
        'oslom_runs': oslom_runs,
        **({} if oslom_higher_runs is None else {'oslom_higher_runs': oslom_higher_runs}),
        **({} if slpa_grouping == 'label' else {'slpa_grouping': slpa_grouping}),
        **({} if not slpa_drop_nested else {'slpa_drop_nested': slpa_drop_nested}),
        **({} if method_settings is None else {'method_settings': method_settings}),
        'n_nodes': graph.number_of_nodes(),
        'n_edges': graph.number_of_edges(),
        **mean,
        **{f'{k}_std': (sum((s[k] - mean[k]) ** 2 for s in shapes) / len(shapes)) ** 0.5 for k in ('k',)},
        **stability,
        'ov_modularity': modularity_ov(graph, first),
        'dq_modularity': directed_modularity(graph, first),
        'lq_modularity': linkrank_modularity(graph, first),
        'dwo_modularity': modularity_dwo(graph, first, weight=None),
        **({} if score_graph is None else {'dwo_modularity_w': modularity_dwo(score_graph, first, weight='weight')}),
        **({} if keep_covers is None else {'covers_dir': str(keep_covers)}),
        **{f'{key}_mean': fmean(q[key] for q in quality) for key in measures},
        **{f'{key}_std': pstdev([q[key] for q in quality]) for key in measures},
        'per_seed_quality': quality,
        'seconds_per_seed': round((time.time() - started) / len(seeds), 1),
        **hub_placement(graph, first),
    }


def cover_filename(graph: str, method: str, arm: str, threshold: float | None, seed: int) -> str:
    """Return the cover file of a seed."""
    return f'{graph}_{method}_{arm}_t{threshold}_s{seed}.json'


def save_cover(directory: Path, cover: Mapping[Any, Sequence[Any]], **meta: Any) -> Path:
    """Write one detected cover to a file.

    Communities are written as a list of member lists.

    Arguments:
        directory: the directory written to, created if absent.
        cover: community -> members, in the form returned by the methods.
        **meta: identifying fields, of which `graph`, `method`, `arm`, `threshold`, and `seed` name the file.

    Returns:
        The path written.

    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / cover_filename(
        meta['graph'],
        meta['method'],
        meta['arm'],
        meta['threshold'],
        meta['seed'],
    )
    path.write_text(json.dumps({**meta, 'communities': [list(m) for m in cover.values()]}))
    return path


def load_cover(path: Path) -> dict[int, list[Any]]:
    """Read a cover written by :func:`save_cover` back into community -> members form."""
    return dict(enumerate(json.loads(path.read_text())['communities']))


def load_sweep_covers(path: Path, nodes: Iterable[Any]) -> list[dict[Any, list[Any]]]:
    """Read a sweep's covers, one per seed, as community -> members.

    The harness writes each seed's cover node -> communities, so every stored id is a JSON object key and a string.
    Each is matched to the graph's node of the same text, so that a graph labelled by strings, by integers, or by both
    is restored alike.

    Arguments:
        path: a sweep's ``covers/<combination_id>.json``.
        nodes: the graph's nodes (or the reference cover's, where every node is in it).

    Returns:
        One cover per seed, in the file's order, in the form built by
        :func:`coverchecks.metrics.covers.nodes_to_comms_dict`.

    Raises:
        ValueError: if two nodes print alike, or a stored id is not one of `nodes`.

    """
    nodes = list(nodes)
    by_text = {str(node): node for node in nodes}
    if len(by_text) != len(nodes):
        msg = "two of the graph's nodes print alike, so a stored id cannot be restored"
        raise ValueError(msg)
    raw = json.loads(path.read_text())
    covers = []
    for seed in raw if isinstance(raw, list) else [raw]:
        cover: dict[Any, list[Any]] = {}
        for key, labels in seed.items():
            if key not in by_text:
                msg = f"{path}: node {key!r} is not one of the graph's"
                raise ValueError(msg)
            node = by_text[key]
            for label in labels:
                members = cover.setdefault(label, [])
                if node not in members:
                    members.append(node)
        covers.append(cover)
    return covers


# a configuration is one weight treatment crossed with one method
WEIGHT_ARMS = ('unweighted', 'weighted')
METHODS = ('oslom', 'slpa', 'ego_splitting', 'cd_dawn')
ALL_ARMS = tuple(f'{weight}:{method}' for weight in WEIGHT_ARMS for method in METHODS)
DEFAULT_ARMS = tuple(f'{weight}:{method}' for weight in WEIGHT_ARMS for method in METHODS[:2])


def parse_arms(values: list[str] | None) -> list[tuple[bool, str]]:
    """Resolve configuration names into the (weighted, method) pairs.

    Arguments:
        values: names as `weight:method`, or None for the four OSLOM and SLPA configurations.

    Returns:
        The pairs, in the order given.

    Raises:
        ValueError: on a name that is not a configuration, listing the ones that are.

    """
    if not values:
        values = list(DEFAULT_ARMS)
    chosen = []
    for value in values:
        if value not in ALL_ARMS:
            msg = f'unknown arm {value!r}. Choose from {", ".join(ALL_ARMS)}'
            raise ValueError(msg)
        weight, method = value.split(':')
        chosen.append((weight == 'weighted', method))
    return chosen


def identity(row: dict[str, Any]) -> tuple[Any, ...]:
    """Return the identity of a result row."""
    return (row['graph'], row['arm'], row['method'], row['threshold'])


def load_existing(path: Path) -> list[dict[str, Any]]:
    """Read the configurations already recorded at `path`.

    Arguments:
        path: the output file.

    Returns:
        The rows found, or an empty list if there are none to read.

    """
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text())
    except json.JSONDecodeError:
        print(f'warning: {path} is not readable JSON. Starting fresh', flush=True)
        return []
    return rows if isinstance(rows, list) else []
