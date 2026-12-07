#!/usr/bin/env python3
"""Detect with the highest-degree nodes removed and then re-attached, on any dataset.

python scripts/eval_hub_conditioning.py --dataset enron \
        --options '{"internal_only": true, "min_weight": 1}' \
        --out runs/enron_hub_conditioning.json

"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import oslom_depth, save_cover, stability_or_reason, strip_weights
from coverchecks.hubs import DEFAULT_TOUCH_RATIO, MAX_PLACED, highest_degree, reattach
from coverchecks.methods.oslom import oslom
from coverchecks.metrics.covers import comms_dict_to_nodes
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.overlapping_modularity import modularity_ov

SEEDS = (42, 43, 44, 45, 46)
# re-attach wherever the hub touches this share of a community
REATTACH_SHARE = 0.25
# the number of top-degree nodes the last arm removes
TOP_HUBS = 5
DEBRIS_MAX = 5
# seconds per OSLOM call, as `scripts/eval_diagnostics.py`
OSLOM_TIMEOUT = 14400


def _slug(label: str) -> str:
    """Turn an arm's label into a filename-safe token for its kept covers."""
    return ''.join(ch if ch.isalnum() else '-' for ch in label).strip('-').lower()


def _neighbours(graph: nx.DiGraph, node: Any) -> set:
    """Return a node's neighbours in either direction."""
    return set(graph.predecessors(node)) | set(graph.successors(node))


def connector_profile(graph: nx.Graph, cover: dict[Any, list[Any]], candidates: list[Any]) -> list[dict[str, Any]]:
    """Measure the number of communities each candidate touches, against the number it is placed in.

    Arguments:
        graph: the corpus.
        cover: one detected cover, community -> members.
        candidates: nodes to profile, highest degree first.

    Returns:
        One record per candidate, in the order given.

    """
    undirected = graph.to_undirected()
    placement = comms_dict_to_nodes(cover)
    k = len(cover)
    profile = []
    for node in candidates:
        neighbours = set(undirected.neighbors(node))
        touched = sum(1 for members in cover.values() if neighbours & set(members))
        placed = len(placement.get(node, []))
        profile.append(
            {
                # the node itself, not `str(node)`
                'node': node,
                'degree': int(undirected.degree(node)),
                'communities_touched': touched,
                'n_communities': k,
                'touch_ratio': touched / k,
                'placed_in': placed,
                'is_connector': bool(touched / k >= DEFAULT_TOUCH_RATIO and placed <= MAX_PLACED),
            },
        )
    return profile


def _arm(  # noqa: PLR0913
    graph: nx.DiGraph,
    label: str,
    hub: Any,
    *,
    scored_on: nx.DiGraph | None = None,
    reattach_rule: str | None = None,
    seeds: tuple[int, ...] = SEEDS,
    oslom_runs: int | None = None,
    oslom_higher_runs: int | None = None,
    keep_covers: Path | None = None,
    dataset: str = 'graph',
    timeout: int = OSLOM_TIMEOUT,
) -> dict[str, Any]:
    """Measure one conditioning rule over `seeds`, scoring against the graph holding the hub.

    Arguments:
        graph: the graph used for detection--the hub may already be removed from it.
        label: the arm's name.
        hub: the connector node at the centre of this rule.
        scored_on: the graph used to measure modularity, when it differs from `graph`.
        reattach_rule: None, 'adjacency', 'degree', or 'er'.
        seeds: the seeds to average over.
        oslom_runs: overrides OSLOM's `-r`/`-hr` together, like `coverchecks.diagnostics`.
        oslom_higher_runs: `-hr` apart from `-r`, for the depth ladder.
        keep_covers: a directory to write every seed's cover to, or None to keep nothing.
        dataset: the corpus name, used to name kept covers.
        timeout: seconds per OSLOM call.

    Returns:
        One row of the hub-conditioning table. Beside the means printed by the table, the row
        carries every seed's own figures (`per_seed`) and every pair of seeds' agreement
        (`agreement_pairs`), with jackknife and seed-bootstrap intervals on the stability
        figures.

    """
    reference = scored_on if scored_on is not None else graph
    # matches `coverchecks.diagnostics.detect_cover`: `-r` and `-hr` move together unless `-hr` is set apart
    depth: dict[str, Any] = oslom_depth(oslom_runs, oslom_higher_runs)
    covers = []
    for seed in seeds:
        cover = oslom(graph, weight=None, threshold=0.1, seed=seed, timeout=timeout, **depth)
        if reattach_rule == 'adjacency':
            neighbours = _neighbours(reference, hub)
            cover = {
                cid: (
                    [*members, hub]
                    if len(neighbours & set(members)) / len(members) >= REATTACH_SHARE
                    else list(members)
                )
                for cid, members in cover.items()
            }
        elif reattach_rule is not None:
            cover, _ = reattach(reference, cover, [hub], null=reattach_rule)
        covers.append(cover)
        if keep_covers is not None:
            save_cover(
                keep_covers,
                cover,
                graph=dataset,
                method='oslom',
                arm=_slug(label),
                threshold=0.1,
                seed=seed,
                oslom_runs=oslom_runs,
                **({} if oslom_higher_runs is None else {'oslom_higher_runs': oslom_higher_runs}),
                rule=label,
            )

    # `onmi_max`, not `onmi`: see the note in `coverchecks/diagnostics.py`
    stability = stability_or_reason(covers, seeds=tuple(seeds))
    per_run = []
    for seed, cover in zip(seeds, covers, strict=True):
        node_to_comms = comms_dict_to_nodes(cover)
        memberships = [len(c) for c in node_to_comms.values()]
        sizes = [len(m) for m in cover.values()]
        per_run.append(
            {
                'seed': seed,
                'k': len(cover),
                'debris_pct': sum(1 for s in sizes if s <= DEBRIS_MAX) / len(sizes) * 100,
                'overlap_pct': sum(1 for m in memberships if m > 1) / len(memberships) * 100,
                'hub_memberships': len(node_to_comms.get(hub, [])),
                # every seed's Q_ov
                'ov_modularity': modularity_ov(reference, cover),
            },
        )
    omega_key = 'omega' if 'omega_mean' in stability else 'omega_sampled'
    row = {
        'arm': label,
        **{
            key: float(np.mean([r[key] for r in per_run])) for key in per_run[0] if key not in ('ov_modularity', 'seed')
        },
        'stability_omega': stability[f'{omega_key}_mean'],
        'stability_onmi_max': stability['onmi_max_mean'],
        'ov_modularity': modularity_ov(reference, covers[0]),
        'dq_modularity': directed_modularity(reference, covers[0]),
        'ov_modularity_mean': float(np.mean([r['ov_modularity'] for r in per_run])),
        'stability_omega_estimated': omega_key == 'omega_sampled',
        **{
            f'stability_{name}_{stat}': stability.get(f'{source}_{stat}')
            for name, source in (('omega', omega_key), ('onmi_max', 'onmi_max'))
            for stat in ('min', 'max', 'se', 'boot_low', 'boot_high')
        },
        'per_seed': [{'seed': seed, **record} for seed, record in zip(seeds, per_run, strict=True)],
        'agreement_pairs': stability['agreement_pairs'],
    }
    print(
        f'  {label:<38} k={row["k"]:>6.1f} debris={row["debris_pct"]:>5.1f}% '
        f'ovl={row["overlap_pct"]:>5.2f}% hub_in={row["hub_memberships"]:>5.1f} '
        f'stabO={row["stability_omega"]:.3f} Qov={row["ov_modularity"]:.3f} '
        f'DQ={row["dq_modularity"]:.3f}',
        flush=True,
    )
    return row


# arms for the comparison
ARM_COUNT = 6


def hub_conditioning(  # noqa: PLR0913
    graph: nx.DiGraph,
    hub: Any,
    top: list[Any],
    *,
    seeds: tuple[int, ...] = SEEDS,
    oslom_runs: int | None = None,
    oslom_higher_runs: int | None = None,
    rules: list[int] | None = None,
    on_row: Callable[[dict[str, Any]], object] | None = None,
    keep_covers: Path | None = None,
    dataset: str = 'graph',
    timeout: int = OSLOM_TIMEOUT,
) -> list[dict[str, Any]]:
    """Run every conditioning rule for one connector.

    Arguments:
        graph: the corpus, weights already stripped.
        hub: the connector at the centre of the re-attachment rules.
        top: the highest-degree nodes, for the bulk-removal arm.
        seeds: the seeds averaged over by each arm.
        oslom_runs: OSLOM's `-r`/`-hr`, or None for its own 10/50.
        oslom_higher_runs: OSLOM's `-hr` apart from `-r`.
        rules: 1-based positions in the plan below to run, or None for all six.
        keep_covers: a directory to write every seed's cover to, or None to keep nothing.
        dataset: the corpus name, used to name kept covers.
        timeout: seconds per OSLOM call.
        on_row: called with each row as it completes, to checkpoint the output.

    Returns:
        One row per rule.

    """
    depth = oslom_depth(oslom_runs, oslom_higher_runs)
    print(
        f'\nhub conditioning on {hub!r}, {len(seeds)} seeds per arm, OSLOM at '
        f'{depth.get("runs", 10)}/{depth.get("higher_runs", 50)}:',
        flush=True,
    )
    without_hub = graph.copy()
    without_hub.remove_node(hub)
    without_top = graph.copy()
    without_top.remove_nodes_from(top[:TOP_HUBS])
    plan = [
        (graph, 'full graph (baseline)', {}),
        (without_hub, 'hub removed', {}),
        (without_hub, 're-attached: adjacency >=25% (retired)', {'scored_on': graph, 'reattach_rule': 'adjacency'}),
        (without_hub, 're-attached: residual, degree null', {'scored_on': graph, 'reattach_rule': 'degree'}),
        (without_hub, 're-attached: residual, ER null', {'scored_on': graph, 'reattach_rule': 'er'}),
        (without_top, f'top-{TOP_HUBS} hubs removed', {}),
    ]
    selected = rule_indices(rules)
    rows = []
    for position, (target, label, extra) in enumerate(plan, start=1):
        if position not in selected:
            continue
        row = _arm(
            target,
            label,
            hub,
            seeds=seeds,
            oslom_runs=oslom_runs,
            oslom_higher_runs=oslom_higher_runs,
            keep_covers=keep_covers,
            dataset=dataset,
            timeout=timeout,
            **extra,  # ty: ignore[invalid-argument-type]
        )
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return rows


def rule_indices(rules: list[int] | None) -> list[int]:
    """Return the plan positions to run: all of them for None, else the requested ones, checked.

    Raises:
        ValueError: if a position is outside 1..ARM_COUNT or repeated.

    """
    if rules is None:
        return list(range(1, ARM_COUNT + 1))
    if len(set(rules)) != len(rules) or not all(1 <= r <= ARM_COUNT for r in rules):
        msg = f'rules must be distinct positions in 1..{ARM_COUNT}, got {rules}'
        raise ValueError(msg)
    return sorted(rules)


def _checked_rules(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[int]:
    """Refuse an incomplete depth or a bad rule list before any detection. Return the rules."""
    if args.oslom_higher_runs is not None and args.oslom_runs is None:
        parser.error('--oslom-higher-runs needs --oslom-runs, so the depth is stated in full')
    try:
        return rule_indices(args.rules)
    except ValueError as error:
        parser.error(str(error))
        raise  # unreachable: parser.error exits


def _resolve(requested: str | None, profile: list[dict[str, Any]], dataset: str) -> Any:
    """Return the node to condition on, in the graph's own spelling.

    Arguments:
        requested: the `--connector` value, or None to take the highest-degree candidate.
        profile: the measured candidates, highest degree first.
        dataset: the dataset name, for the error message.

    Returns:
        The node, with the graph's own type.

    Raises:
        SystemExit: if `requested` points to no profiled candidate.

    """
    if requested is None:
        return profile[0]['node']
    for row in profile:
        if str(row['node']) == requested:
            return row['node']
    names = ', '.join(str(r['node']) for r in profile)
    msg = f'--connector {requested!r} is not amongst the profiled candidates on {dataset}. Profiled: {names}'
    raise SystemExit(msg)


def main() -> int:
    """Profile the corpus's top-degree node, then measure every conditioning rule on it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='enron')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--options', default='{}', help='dataset loader options, as JSON')
    parser.add_argument(
        '--connector',
        default=None,
        help='the node to condition on. Default is the highest-degree node',
    )
    parser.add_argument(
        '--profile-only',
        action='store_true',
        help='measure the connector and stop, without running the six arms',
    )
    parser.add_argument('--seeds', type=int, nargs='*', default=list(SEEDS))
    parser.add_argument(
        '--oslom-runs',
        type=int,
        default=None,
        help="OSLOM's -r and -hr together. Default is its own 10/50",
    )
    parser.add_argument(
        '--oslom-higher-runs',
        type=int,
        default=None,
        help="OSLOM's -hr apart from -r (needs --oslom-runs). The depth ladder runs 3/3, 5/5, 10/10, 10/50, and 20/50",
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=OSLOM_TIMEOUT,
        help='per OSLOM call, seconds, the profiling call included',
    )
    parser.add_argument(
        '--keep-covers',
        action='store_true',
        help="write every arm's cover at every seed to <out stem>_covers/",
    )
    parser.add_argument(
        '--rules',
        type=int,
        nargs='+',
        default=None,
        help=f'run only these rules, by position 1..{ARM_COUNT} in the plan '
        '(1 is the baseline). Default all. Each job then has its own --out',
    )
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    if args.keep_covers and args.out is None:
        parser.error('--keep-covers needs --out, which points to the covers directory')
    covers_dir = args.out.with_name(f'{args.out.stem}_covers') if args.keep_covers else None
    rules = _checked_rules(parser, args)

    options = json.loads(args.options)
    graph = strip_weights(load_dataset(args.dataset, args.data_dir, options))
    print(
        f'{args.dataset}: {graph.number_of_nodes():,} nodes / '
        f'{graph.number_of_edges():,} edges  (options={options or "none"})',
        flush=True,
    )

    top = highest_degree(graph)  # distinct neighbours, ties by label

    # one cover, at the first seed, purely to profile the candidates
    depth: dict[str, Any] = oslom_depth(args.oslom_runs, args.oslom_higher_runs)
    print('\nprofiling candidates against one cover (seed 42):', flush=True)
    profile = connector_profile(
        graph,
        oslom(graph, weight=None, threshold=0.1, seed=42, timeout=args.timeout, **depth),
        top[: TOP_HUBS * 2],
    )
    print(f'{"node":<36} {"deg":>6} {"touched":>8} {"ratio":>7} {"placed":>7}  connector?')
    for row in profile:
        print(
            f'{row["node"]!s:<36} {row["degree"]:>6} '
            f'{row["communities_touched"]:>8} {row["touch_ratio"]:>7.1%} '
            f'{row["placed_in"]:>7}  {"YES" if row["is_connector"] else "no"}',
            flush=True,
        )
    print(f'\nthreshold: touch ratio >= {DEFAULT_TOUCH_RATIO:.0%} while placed in <= {MAX_PLACED}.')

    hub = _resolve(args.connector, profile, args.dataset)
    if not any(r['is_connector'] for r in profile):
        print(
            f'\nwarning: NO node in the top {len(profile)} meets the connector criterion on '
            f'{args.dataset}. The conditioning rules describe a situation absent from this graph.',
            flush=True,
        )

    payload: dict[str, Any] = {
        'dataset': args.dataset,
        'options': options,
        'connector': hub,
        'seeds': list(args.seeds),
        'oslom_runs': args.oslom_runs,
        **({} if args.oslom_higher_runs is None else {'oslom_higher_runs': args.oslom_higher_runs}),
        'profile': profile,
        'hub_conditioning': [],
        # a partial file must not read as a result
        'arms_expected': len(rules),
        'rules': rules,
        'complete': False,
    }

    def save() -> None:
        """Write the measurements so far."""
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=1) + '\n')

    # written after every arm
    save()
    if not args.profile_only:
        hub_conditioning(
            graph,  # ty: ignore[invalid-argument-type]
            hub,
            top,
            seeds=tuple(args.seeds),
            oslom_runs=args.oslom_runs,
            oslom_higher_runs=args.oslom_higher_runs,
            rules=rules,
            on_row=lambda row: (payload['hub_conditioning'].append(row), save()),
            keep_covers=covers_dir,
            dataset=args.dataset,
            timeout=args.timeout,
        )
        payload['complete'] = len(payload['hub_conditioning']) == len(rules)
        save()

    if args.out:
        arms = len(payload['hub_conditioning'])
        state = 'complete' if payload['complete'] else f'PARTIAL, {len(rules)} expected'
        print(f'\nWrote {args.out} ({arms} arm(s), {state})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
