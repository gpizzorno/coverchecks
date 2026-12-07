#!/usr/bin/env python3
"""Run the reference-free diagnostics on a registered dataset.

python scripts/eval_diagnostics.py --dataset email-eu-core --out runs/x.json            # defaults: OSLOM at 10/50, five seeds
python scripts/eval_diagnostics.py --preset enron --out runs/enron_diagnostics.json
python scripts/eval_diagnostics.py --preset enron --arms weighted:slpa                  # one arm only
python scripts/eval_diagnostics.py --preset enron --keep-covers --out runs/x.json       # + covers
python scripts/eval_diagnostics.py --preset enron --arms weighted:slpa unweighted:slpa \
        --slpa-grouping components --slpa-drop-nested --out runs/c16_published.json     # SLPA as published
python scripts/eval_diagnostics.py --preset advogato --arms unweighted:cd_dawn \
        --seeds 42 ... 61 --keep-covers --out runs/c19/advogato_cddawn_unweighted.json  # one gridless arm

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from coverchecks.datasets import load_dataset
from coverchecks.diagnostics import (
    ALL_ARMS,
    OMEGA_BUDGET_GIB,
    REALDATA_DEFAULTS,
    SLPA_THRESHOLDS,
    identity,
    load_existing,
    oslom_depth,
    parse_arms,
    run_arm,
)
from coverchecks.weights import constant_weights, permute_weights, strip_weights

SEEDS = (42, 43, 44, 45, 46)

# settings without a preset
DEFAULTS: dict[str, Any] = {
    'datasets': [],
    'slpa_thresholds': list(SLPA_THRESHOLDS),
    'oslom_runs': None,
    'seeds': list(SEEDS),
    'options': {},
}

# named argument bundles
PRESETS: dict[str, dict[str, Any]] = {
    # `internal_only` keeps the @enron.com addresses
    'enron': {
        'datasets': ['enron'],
        'slpa_thresholds': [0.15],
        'oslom_runs': 3,
        'seeds': [42, 43, 44],
        'options': {'internal_only': True, 'min_weight': 1},
    },
    'advogato': {
        'datasets': ['advogato'],
        'slpa_thresholds': [0.15],
        'oslom_runs': None,
        'seeds': list(SEEDS),
        'options': {},
    },
    # the scale arm
    'enron-full': {
        'datasets': ['enron'],
        'slpa_thresholds': [0.15],
        'oslom_runs': 3,
        'seeds': [42, 43, 44],
        'options': {'internal_only': False, 'min_weight': 1},
    },
}


def _load_graph(name: str, data_dir: Path, options: dict, permute_seed: int | None, *, constant: bool = False):
    """Load one dataset, replacing its edge weights first where a control was asked for."""
    graph = load_dataset(name, data_dir, options)
    if permute_seed is not None:
        print(
            f'Weights permuted at seed {permute_seed}: the weighted arms below are a control, '
            'not a measurement of this graph',
            flush=True,
        )
        return permute_weights(graph, permute_seed)
    if constant:
        print(
            'Every weight set to 1.0: the weighted arms below are a control, not a measurement of this graph',
            flush=True,
        )
        return constant_weights(graph)
    return graph


def _depth_label(parser: argparse.ArgumentParser, runs: int | None, higher: int | None) -> str:
    """Refuse `-hr` without `-r` before any graph is loaded. Return the depth as `r/hr`."""
    if higher is not None and runs is None:
        parser.error('--oslom-higher-runs needs --oslom-runs, so the depth is stated in full')
    depth = oslom_depth(runs, higher)
    return f'{depth.get("runs", 10)}/{depth.get("higher_runs", 50)}'


def _datasets(parser: argparse.ArgumentParser, named: list[str] | None, preset: dict[str, Any]) -> list[str]:
    """Return the graphs to run: those named by --dataset, or the preset's. Refuse a run that names none."""
    datasets = named or preset['datasets']
    if not datasets:
        parser.error('name the graphs with --dataset, or a --preset that names them')
    return datasets


def main() -> int:  # noqa: PLR0915
    """Run every arm on every requested dataset and write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--preset',
        choices=sorted(PRESETS),
        default=None,
        help='named bundle of the settings below. Individual flags override it',
    )
    parser.add_argument(
        '--dataset',
        nargs='+',
        default=None,
        help='dataset names as accepted by coverchecks.datasets.load_dataset',
    )
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    parser.add_argument('--slpa-thresholds', type=float, nargs='+', default=None)
    parser.add_argument(
        '--slpa-grouping',
        choices=('label', 'components'),
        default='label',
        help="SLPA's grouping rule: 'label' (the default), or "
        "'components' as published. A control like the weight "
        'ones: give each grouping arm its own --out',
    )
    parser.add_argument(
        '--slpa-drop-nested',
        action='store_true',
        help="remove SLPA's nested communities after grouping, as published",
    )
    parser.add_argument(
        '--oslom-runs',
        type=int,
        default=None,
        help="OSLOM -r/-hr together. Omit for OSLOM's own 10/50",
    )
    parser.add_argument(
        '--oslom-higher-runs',
        type=int,
        default=None,
        help='OSLOM -hr apart from -r (needs --oslom-runs), e.g. --oslom-runs 10 '
        '--oslom-higher-runs 50 for 10/50 under a preset that lowers it',
    )
    parser.add_argument('--min-weight', type=int, default=None, help='enron only')
    parser.add_argument(
        '--internal-only',
        action='store_true',
        default=None,
        help='enron only: keep @enron.com addresses',
    )
    parser.add_argument(
        '--permute-weights',
        type=int,
        default=None,
        metavar='SEED',
        help='shuffle edge weights across edges at SEED before running, '
        'preserving the weight distribution exactly and destroying its '
        'association with the topology. See '
        'coverchecks.diagnostics.permute_weights. Affects weighted arms only--'
        'an unweighted arm strips the weights either way.',
    )
    parser.add_argument(
        '--constant-weights',
        action='store_true',
        help='set every edge weight to 1.0 before running, so a weighted arm runs '
        "the detector's weighted code path on a channel that carries nothing. "
        'Affects weighted arms only. Exclusive with '
        '--permute-weights.',
    )
    parser.add_argument('--timeout', type=int, default=14400, help='per OSLOM call, seconds')
    parser.add_argument(
        '--arms',
        nargs='+',
        default=None,
        metavar='WEIGHT:METHOD',
        help=f'arms to run. Default all four. One of: {", ".join(ALL_ARMS)}',
    )
    parser.add_argument(
        '--max-omega-gib',
        type=float,
        default=OMEGA_BUDGET_GIB,
        help='skip stability, recording why, when a cover would need more than this',
    )
    parser.add_argument(
        '--keep-covers',
        action='store_true',
        help="write every seed's cover to <out stem>_covers/ beside --out",
    )
    parser.add_argument(
        '--no-resume',
        action='store_true',
        help='recompute arms already recorded in --out instead of skipping them',
    )
    parser.add_argument('--out', type=Path, default=Path('runs/diagnostics.json'))
    args = parser.parse_args()
    if args.constant_weights and args.permute_weights is not None:
        parser.error('--constant-weights and --permute-weights are separate controls. Run each to its own --out')

    preset = dict(PRESETS.get(args.preset, DEFAULTS))
    datasets = _datasets(parser, args.dataset, preset)
    seeds = tuple(args.seeds or preset['seeds'])
    thresholds = args.slpa_thresholds or preset['slpa_thresholds']
    oslom_runs = args.oslom_runs if args.oslom_runs is not None else preset['oslom_runs']
    depth = _depth_label(parser, oslom_runs, args.oslom_higher_runs)
    options = dict(preset['options'])
    if args.min_weight is not None:
        options['min_weight'] = args.min_weight
    if args.internal_only is not None:
        options['internal_only'] = args.internal_only

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wanted = parse_arms(args.arms)
    covers_dir = args.out.with_name(f'{args.out.stem}_covers') if args.keep_covers else None
    if covers_dir is not None:
        print(f'keeping covers in {covers_dir}', flush=True)

    # rows already on disk are kept and their arms skipped
    rows: list[dict[str, Any]] = [] if args.no_resume else load_existing(args.out)
    done = {identity(row) for row in rows}
    if rows:
        print(f'resuming: {len(rows)} arm(s) already in {args.out}', flush=True)

    for name in datasets:
        weighted_graph = _load_graph(name, args.data_dir, options, args.permute_weights, constant=args.constant_weights)
        # built only if an unweighted arm runs
        unweighted_graph = strip_weights(weighted_graph) if any(not w for w, _ in wanted) else None
        print(
            f'\n{name}: {weighted_graph.number_of_nodes():,} nodes / '
            f'{weighted_graph.number_of_edges():,} edges  '
            f'(options={options or "none"}, oslom depth={depth}, '
            f'seeds={list(seeds)})',
            flush=True,
        )

        for weighted, method in wanted:
            graph = weighted_graph if weighted else unweighted_graph
            assert graph is not None  # unweighted_graph is built iff an unweighted arm runs
            arm = 'weighted' if weighted else 'unweighted'
            for threshold in [0.1] if method == 'oslom' else thresholds if method == 'slpa' else [None]:
                if (name, arm, method, threshold) in done:
                    print(f'  skipping {arm}:{method} t={threshold} on {name}, already recorded', flush=True)
                    continue
                # `score_graph` is the weighted graph for both arms
                row = run_arm(
                    graph,
                    name,
                    method,
                    threshold,
                    weighted=weighted,
                    seeds=seeds,
                    oslom_runs=oslom_runs,
                    oslom_higher_runs=args.oslom_higher_runs,
                    slpa_grouping=args.slpa_grouping,
                    slpa_drop_nested=args.slpa_drop_nested,
                    # the gridless methods run at their documented defaults
                    method_settings=REALDATA_DEFAULTS.get(method),
                    timeout=args.timeout,
                    omega_budget_gib=args.max_omega_gib,
                    score_graph=weighted_graph,
                    keep_covers=covers_dir,
                    provenance={
                        'options': dict(options),
                        'permuted_weights_seed': args.permute_weights,
                        'constant_weights': args.constant_weights,
                    },
                )
                # the control is recorded on the row
                row.update(
                    options=dict(options),
                    permuted_weights_seed=args.permute_weights,
                    constant_weights=args.constant_weights,
                )
                rows.append(row)
                stability = (
                    f'{row["omega_mean"]:.3f}'
                    if 'omega_mean' in row
                    else f'skipped, {row["omega_estimate_gib"]:.0f} GiB'
                )
                print(
                    f'{name:<18}{method:<7}{row["arm"]:<11}t={threshold!s:<5} '
                    f'k={row["k"]:>7.1f}  cover={row["coverage_pct"]:>5.1f}%  '
                    f'debris={row["debris_pct"]:>5.1f}%  '
                    f'stab_omega={stability}  '
                    f'{row["seconds_per_seed"]:>7.1f}s/seed',
                    flush=True,
                )
                # written after every arm
                args.out.write_text(json.dumps(rows, indent=1))

    args.out.write_text(json.dumps(rows, indent=1))
    print(f'\nWrote {len(rows)} arms to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
