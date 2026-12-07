#!/usr/bin/env python3
"""Compute cross-stream stability for the consensus sweep and report the trend in run count.

python scripts/analyse_consensus.py --prefix advogato_undir_ --out runs/consensus_curve_advogato_undir.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from research_helpers.sweep import confidence_interval

from coverchecks.cluster.grid import Manifest
from coverchecks.cover_store import find_cover, prefetch
from coverchecks.datasets import load_dataset
from coverchecks.metrics.cluster_stats import cover_shape
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi

STREAM_PATTERN = re.compile(r'^(?P<prefix>.*?)consensus_tau(?P<tau>\d+)_s(?P<stream>\d+)$')


def _covers_for(run_dir: Path, restore: Callable[[str], Any] = str) -> dict[str, dict[Any, list[Any]]]:
    """Map combination_id -> cover, for every cover saved by the run.

    Arguments:
        run_dir: one stream directory.
        restore: maps a stored node key back to the node in the graph's own spelling. JSON object
            keys are always strings, so a graph with integer nodes comes back with
            every node renamed and matching nothing—see `_restorer`.

    Returns:
        Combination id -> cover, as community label -> member nodes.

    """
    results = run_dir / 'results.csv'
    if not results.exists():
        return {}
    frame = pd.read_csv(results)
    covers = {}
    for _, row in frame.iterrows():
        path = find_cover(run_dir, row['combination_id'])
        if path is None:
            continue
        raw = json.loads(path.read_text())
        node_to_comms = raw[0] if isinstance(raw, list) else raw
        cover: dict[Any, list[Any]] = defaultdict(list)
        for node, labels in node_to_comms.items():
            for label in labels:
                cover[label].append(restore(node))
        covers[row['combination_id']] = dict(cover)
    return covers


def _restorer(nodes: list[Any]) -> Callable[[str], Any]:
    """Build the map from a stored cover key back to the graph's own node object.

    Arguments:
        nodes: the graph's nodes.

    Returns:
        A callable mapping a stored key to the matching node, leaving unknown keys alone.

    """
    by_text = {str(node): node for node in nodes}
    return lambda key: by_text.get(key, key)


def available_prefixes(runs_dir: Path) -> dict[str, list[Path]]:
    """Return `{prefix: [run dir, ...]}` for every consensus sweep present."""
    found: dict[str, list[Path]] = defaultdict(list)
    for run_dir in sorted(runs_dir.glob('*consensus_tau*_s*')):
        if match := STREAM_PATTERN.match(run_dir.name):
            found[match.group('prefix')].append(run_dir)
    return dict(found)


def _dataset_for(run_dirs: list[Path]) -> tuple[str, dict]:
    """Return the dataset name and options shared by every stream in this sweep.

    Arguments:
        run_dirs: the stream directories of one sweep.

    Returns:
        The dataset name and its loader options.

    Raises:
        ValueError: if the streams disagree, which would make any comparison between them
            meaningless.

    """
    seen = {}
    for run_dir in run_dirs:
        manifest = Manifest.load(run_dir)
        seen[run_dir.name] = (manifest.dataset, json.dumps(manifest.dataset_options, sort_keys=True))
    distinct = set(seen.values())
    if len(distinct) > 1:
        detail = ', '.join(f'{name}: {dataset}' for name, (dataset, _) in sorted(seen.items()))
        msg = f'these streams were run on different datasets and cannot be compared—{detail}'
        raise ValueError(msg)
    dataset, options = distinct.pop()
    return dataset, json.loads(options)


def _group_by_setting(
    runs_dir: Path,
    prefix: str,
    restore: Callable[[str], Any] = str,
) -> dict[tuple[float, int], list[dict]]:
    """Collect every stream's converged cover, keyed by the (tau, n_runs) it came from."""
    grouped: dict[tuple[float, int], list[dict]] = defaultdict(list)
    for run_dir in sorted(runs_dir.glob(f'{prefix}consensus_tau*_s*')):
        match = STREAM_PATTERN.match(run_dir.name)
        if not match or match.group('prefix') != prefix:
            continue
        if not (run_dir / 'results.csv').exists():
            print(f'  skipping {run_dir.name}: not collected')
            continue
        frame = pd.read_csv(run_dir / 'results.csv')
        covers = _covers_for(run_dir, restore)
        for _, row in frame.iterrows():
            cover = covers.get(row['combination_id'])
            if cover:
                grouped[(float(row['tau']), int(row['n_runs']))].append(cover)
    return grouped


def _node_set(reading: list[Path], data_dir: str) -> tuple[str, dict, list[Any]]:
    """Load the node set required for scoring the covers.

    Arguments:
        reading: the stream directories of one sweep.
        data_dir: the directory holding the dataset.

    Returns:
        The dataset name, its loader options, and its sorted nodes.

    """
    dataset, options = _dataset_for(reading)
    graph = load_dataset(dataset, data_dir, options)
    nodes = sorted(graph.nodes())
    print(
        f'node set from the manifests: {dataset} ({len(nodes):,} nodes)' + (f', options {options}' if options else ''),
    )
    return dataset, options, nodes


class DisjointNodeSetError(RuntimeError):
    """Raised when the covers and the graph share no nodes, which no metric in this script can detect."""


def _require_shared_nodes(grouped: dict[tuple[float, int], list[dict]], nodes: list[Any], dataset: str) -> None:
    """Refuse to score covers that do not live on the graph's node set.

    Arguments:
        grouped: the covers, keyed by `(tau, n_runs)`.
        nodes: the graph's nodes.
        dataset: the dataset name, for the message.

    Raises:
        DisjointNodeSetError: if no cover node appears in the graph's node set.

    """
    universe = set(nodes)
    seen: set[Any] = set()
    for covers in grouped.values():
        for cover in covers:
            for members in cover.values():
                seen.update(members)
    shared = seen & universe
    if not shared:
        sample_cover = sorted(map(repr, list(seen)[:3]))
        sample_graph = [repr(n) for n in nodes[:3]]
        msg = (
            f'the stored covers share no nodes with {dataset} '
            f'({len(seen):,} cover nodes, {len(universe):,} graph nodes). '
            f'Omega would report 1.000 for this rather than failing. '
            f'Cover nodes look like {", ".join(sample_cover)}. '
            f'Graph nodes look like {", ".join(sample_graph)}'
        )
        raise DisjointNodeSetError(msg)
    if len(shared) < len(seen):
        print(
            f'warning: {len(seen) - len(shared):,} of {len(seen):,} cover nodes are not in the '
            f'{dataset} node set and will be ignored',
        )


def _write(out: Path | None, rows: list[dict[str, Any]], **provenance: Any) -> None:
    """Write the curve for the emitters, recording which sweep it came from."""
    if out is None:
        return
    payload = {**provenance, 'cells': rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'\nWrote {len(rows)} cells to {out}')


#: Draws for the stream bootstrap.
STREAM_DRAWS = 5000


def stream_intervals(matrix: list[list[float]], draws: int = STREAM_DRAWS, seed: int = 42) -> dict[str, float]:
    """Compute intervals on the mean pairwise agreement that resample streams, not pairs.

    Arguments:
        matrix: symmetric pairwise agreement between streams, diagonal ignored.
        draws: bootstrap replicates.
        seed: for the resampling.

    Returns:
        `stream_low`, `stream_high` (percentile, 95 %), `jackknife_se`, `jackknife_low`, `jackknife_high`.

    """
    import random  # noqa: PLC0415
    import statistics  # noqa: PLC0415

    from scipy import stats as scipy_stats  # noqa: PLC0415

    count = len(matrix)

    def mean_over(indices: list[int]) -> float | None:
        values = [matrix[a][b] for i, a in enumerate(indices) for b in indices[i + 1 :] if a != b]
        return sum(values) / len(values) if values else None

    rng = random.Random(seed)
    replicates = []
    for _ in range(draws):
        value = mean_over([rng.randrange(count) for _ in range(count)])
        if value is not None:
            replicates.append(value)
    replicates.sort()
    leave_out = [mean_over([j for j in range(count) if j != i]) for i in range(count)]
    leave_out = [v for v in leave_out if v is not None]
    full = mean_over(list(range(count)))
    if len(leave_out) > 1:
        centre = statistics.fmean(leave_out)
        se = ((count - 1) / count * sum((v - centre) ** 2 for v in leave_out)) ** 0.5
        quantile = float(scipy_stats.t.ppf(0.975, count - 1))
    else:
        se, quantile = float('nan'), float('nan')
    assert full is not None
    return {
        'stream_low': replicates[int(0.025 * len(replicates))],
        'stream_high': replicates[min(len(replicates) - 1, int(0.975 * len(replicates)))],
        'jackknife_se': se,
        'jackknife_low': full - quantile * se,
        'jackknife_high': full + quantile * se,
    }


def _score_cells(grouped: dict[tuple[float, int], list[dict]], nodes: list[Any]) -> list[dict[str, Any]]:
    """Score every `(tau, n_runs)` cell by agreement between its independent streams.

    Arguments:
        grouped: the covers, keyed by `(tau, n_runs)`.
        nodes: the node set used to score every cover.

    Returns:
        One row per cell, in `(tau, n_runs)` order.

    """
    rows = []
    for (tau, n_runs), covers in sorted(grouped.items()):
        if len(covers) < 2:  # noqa: PLR2004
            print(f'  tau={tau} n_runs={n_runs}: only {len(covers)} stream(s), skipping')
            continue
        omegas, onmis = [], []
        matrix = [[1.0] * len(covers) for _ in covers]
        for i, first in enumerate(covers):
            for j, second in enumerate(covers[i + 1 :], start=i + 1):
                omega = omega_index(first, second, nodes=nodes)
                matrix[i][j] = matrix[j][i] = omega
                omegas.append(omega)
                onmis.append(overlapping_nmi(first, second, variant='max', nodes=nodes))
        sizes = [len(c) for c in covers]
        shapes = [cover_shape(c) for c in covers]
        # the interval is over the pairwise stream comparisons, not over the streams: it says how
        # well this cell's agreement is resolved
        interval = confidence_interval(omegas)
        rows.append(
            {
                'tau': tau,
                'n_runs': n_runs,
                'streams': len(covers),
                'n_pairs': len(omegas),
                # full precision, so that rounding happens once, at print
                'omega': sum(omegas) / len(omegas),
                'omega_low': interval.low,
                'omega_high': interval.high,
                'omega_min': min(omegas),
                'onmi': sum(onmis) / len(onmis),
                'k_mean': sum(sizes) / len(sizes),
                # cover shape travels with every stability figure, since stability can move with shape
                # rather than quality
                'overlap_pct': sum(s['overlap_pct'] for s in shapes) / len(shapes),
                'memberships_per_node': sum(s['memberships_per_node'] for s in shapes) / len(shapes),
                'omega_matrix': matrix,
                **stream_intervals(matrix),
            },
        )
    return rows


def main() -> int:
    """Group covers by (tau, n_runs) across streams and report pairwise agreement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', default='runs')
    parser.add_argument('--data-dir', default='data')
    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help='write the curve as JSON for the emitters to read, e.g. runs/consensus_curve_advogato_undir.json',
    )
    parser.add_argument(
        '--prefix',
        required=True,
        help='run-directory prefix of one sweep, e.g. advogato_undir_. A prefix is named rather than globbed '
        'over, so that two sweeps are never averaged together. The directories read are printed',
    )
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    present = available_prefixes(runs_dir)
    reading = present.get(args.prefix, [])

    if not reading:
        print(f'No collected consensus runs found under prefix {args.prefix!r}.')
        if present:
            print('Sweeps present: ' + ', '.join(f'{p!r} ({len(dirs)} streams)' for p, dirs in sorted(present.items())))
        else:
            print('Run `plan`, submit, then `collect` first.')
        return 1

    print(
        f'reading {len(reading)} run directories under prefix {args.prefix!r}: '
        + ', '.join(d.name for d in reading)
        + '\n',
    )

    dataset, options, nodes = _node_set(reading, args.data_dir)

    prefetch(reading)  # one pass per archive, for covers stored only in archives
    grouped = _group_by_setting(runs_dir, args.prefix, _restorer(nodes))
    if not grouped:
        print(f'\nNo collected consensus runs found under prefix {args.prefix!r}.')
        print('Run `plan`, submit, then `collect` first.')
        return 1
    _require_shared_nodes(grouped, nodes, dataset)

    rows = _score_cells(grouped, nodes)
    table = pd.DataFrame(rows)
    print('\ncross-stream stability (mean pairwise Omega between independent streams):')
    print(table.to_string(index=False))
    print(f'\nno stored single-run baseline for {dataset}. Run scripts/eval_diagnostics.py to measure one')
    print('\nTrend in n_runs—this is the question that motivates the sweep:')
    for tau, group in table.groupby('tau'):
        ordered = group.sort_values('n_runs')
        trend = ' -> '.join(f'{r.n_runs}:{r.omega:.3f}' for r in ordered.itertuples())  # ty: ignore[missing-attribute]
        print(f'  tau={tau}  {trend}')

    _write(args.out, rows, dataset=dataset, options=options, prefix=args.prefix, n_nodes=len(nodes))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
