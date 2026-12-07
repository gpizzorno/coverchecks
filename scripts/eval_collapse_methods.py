#!/usr/bin/env python3
"""Collapse any method's covers to one membership per node, on any planted suite.

# the graphs held by a suite for a method, numbered for an array
python scripts/eval_collapse_methods.py --method ego-splitting --suite lfr50k-replicated --runs-dir runs --list
# one array element: graphs (element - 1) * per_task + 1 .. element * per_task, one JSON each
python scripts/eval_collapse_methods.py --method ego-splitting --suite lfr50k-replicated \
        --runs-dir runs --runs-dir $HL26/runs --element $SLURM_ARRAY_TASK_ID --per-task 1 \
        --out-dir runs/collapse/egosplit_lfr50k
# one file per method and suite
python scripts/eval_collapse_methods.py --merge runs/collapse/egosplit_lfr50k --out runs/collapse_egosplit_lfr50k.json

"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.diagnostics import load_sweep_covers
from coverchecks.scoring import _score_against_reference

METRICS = ('omega', 'onmi', 'f1')


def _sibling(name: str) -> Any:
    """Import a sibling script as a module, like `eval_partition_ceiling.py`'s import of `compare_methods.py`."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f'{name}.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cm = _sibling('compare_methods')
ceil = _sibling('eval_partition_ceiling')
rec = _sibling('eval_overlap_recovery')


def graphs(roots: list[Path], suite: str, method: str) -> dict[str, tuple[Path, ...]]:
    """Return each graph's sweeps of `method` in `suite`, gathered from every root, in `compare_methods` order."""
    globs = cm.SUITES[suite]['sweep'][method]
    found: dict[str, list[Path]] = {}
    for root in roots:
        for stem, dirs in cm.by_graph(root, globs).items():
            found.setdefault(stem, []).extend(dirs)
    return {stem: tuple(sorted(dirs, key=lambda d: d.name)) for stem, dirs in sorted(found.items())}


def _held(cover: dict[Any, list[Any]]) -> dict[Any, set[Any]]:
    placed: dict[Any, set[Any]] = {}
    for community, members in cover.items():
        for node in members:
            placed.setdefault(node, set()).add(community)
    return placed


def assigned_by_planted(cover: dict[Any, list[Any]], truth: dict[Any, list[Any]]) -> dict[int, float]:
    """Mean number of communities a node is assigned, by the number it was planted in (unplaced nodes count zero)."""
    detected, planted = _held(cover), _held(truth)
    by_count: dict[int, list[int]] = {}
    for node, held in planted.items():
        by_count.setdefault(len(held), []).append(len(detected.get(node, ())))
    return {count: statistics.fmean(values) for count, values in sorted(by_count.items())}


def overlapping_memberships(cover: dict[Any, list[Any]], truth: dict[Any, list[Any]]) -> dict[str, float | None]:
    """Membership recall over nodes planted in multiple communities, and precision over those detected in multiple."""
    detected, planted = _held(cover), _held(truth)
    forward, backward = rec._best_match(cover, truth), rec._best_match(truth, cover)  # noqa: SLF001
    wanted = [(node, t) for node, held in planted.items() if len(held) > 1 for t in held]
    found = [(node, d) for node, held in detected.items() if len(held) > 1 for d in held]
    return {
        'membership_recall_overlapping': (
            sum(1 for node, t in wanted if node in backward[t]) / len(wanted) if wanted else None
        ),
        'membership_precision_overlapping': (
            sum(1 for node, d in found if node in forward[d]) / len(found) if found else None
        ),
    }


def _mean_dicts(records: Sequence[Mapping[Any, float | None]]) -> dict[Any, float | None]:
    keys = {key for record in records for key in record}
    out: dict[Any, float | None] = {}
    for key in sorted(keys, key=str):
        values = [record[key] for record in records if record.get(key) is not None]
        out[key] = statistics.fmean(cast('list[float]', values)) if values else None
    return out


def measure(stem: str, dirs: tuple[Path, ...], data_dir: str, seed: int, *, with_ceiling: bool) -> dict[str, Any]:
    """Score every setting of one graph's pooled grid, detected and collapsed, and the selected setting's recovery."""
    manifest = json.loads((dirs[0] / 'manifest.json').read_text())
    graph = load_dataset(manifest['dataset'], data_dir, manifest.get('dataset_options'))
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    nodes = sorted(graph.nodes())
    settings: list[dict[str, Any]] = []
    seen: dict[tuple, Path] = {}
    covers_of: dict[int, tuple[Path, str]] = {}
    for run_dir in dirs:
        sweep = json.loads((run_dir / 'manifest.json').read_text())
        names = cm._setting_names(sweep['grid'])  # noqa: SLF001
        for row in cm._control_rows(list(csv.DictReader((run_dir / 'results.csv').open()))):  # noqa: SLF001
            key = cm._key(row, names)  # noqa: SLF001
            if key in seen:
                msg = f'{stem}: setting {dict(key)} ran in both {seen[key]} and {run_dir}'
                raise ValueError(msg)
            seen[key] = run_dir
            covers = load_sweep_covers(cover_file(run_dir, row['combination_id']), nodes)
            detected = [_score_against_reference(cover, truth, nodes) for cover in covers]
            collapsed = [
                _score_against_reference(ceil.collapse(cover, ceil.arc_majority(graph, cover)), truth, nodes)
                for cover in covers
            ]
            covers_of[len(settings)] = (run_dir, row['combination_id'])
            settings.append(
                {
                    'setting': dict(key),
                    'sweep': run_dir.name,
                    'seeds': len(covers),
                    'detected': {m: statistics.fmean(s[m] for s in detected) for m in METRICS},
                    'collapsed': {m: statistics.fmean(s[m] for s in collapsed) for m in METRICS},
                    'sweep_gt_omega_mean': float(row['gt_omega_mean']) if row.get('gt_omega_mean') else None,
                },
            )
    if not settings:
        msg = f'{stem}: no settings in {[d.name for d in dirs]}'
        raise ValueError(msg)
    # the first of tied settings wins, in sweep order, like the tie-break in `compare_methods.selected_row`
    selected = max(range(len(settings)), key=lambda i: (settings[i]['detected']['omega'], -i))
    reselected = max(range(len(settings)), key=lambda i: (settings[i]['collapsed']['omega'], -i))
    run_dir, combination = covers_of[selected]
    chosen = load_sweep_covers(cover_file(run_dir, combination), nodes)
    n_nodes = len(nodes)
    held = [len(h) for h in _held(truth).values()]
    record = {
        'stem': stem,
        'mu': cm._mu(stem),  # noqa: SLF001
        'n_nodes': n_nodes,
        'planted_overlap': 100.0 * sum(1 for h in held if h > 1) / n_nodes,
        'planted_communities': len(truth),
        'settings': settings,
        'selected': selected,
        'reselected': reselected,
        'at_selected': {
            'assigned_by_planted': _mean_dicts([assigned_by_planted(c, truth) for c in chosen]),
            'recovery': _mean_dicts(
                [{**rec.recovery(c, truth, n_nodes), **overlapping_memberships(c, truth)} for c in chosen],
            ),
            'communities': statistics.fmean(len(c) for c in chosen),
        },
    }
    if with_ceiling:
        record['ceiling'] = ceil.ceiling(graph, truth, nodes, seed)
    return record


def measure_selected(stem: str, dirs: tuple[Path, ...], data_dir: str) -> dict[str, Any]:
    """Return only the recovery of the setting selected by the matched protocol, read from the sweeps' rows."""
    manifest = json.loads((dirs[0] / 'manifest.json').read_text())
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    nodes = sorted(load_dataset(manifest['dataset'], data_dir, manifest.get('dataset_options')).nodes())
    row, run_dir = cm.selected_row(dirs)
    names = cm._setting_names(json.loads((run_dir / 'manifest.json').read_text())['grid'])  # noqa: SLF001
    chosen = load_sweep_covers(cover_file(run_dir, row['combination_id']), nodes)
    held = [len(h) for h in _held(truth).values()]
    n_nodes = len(nodes)
    return {
        'stem': stem,
        'mu': cm._mu(stem),  # noqa: SLF001
        'n_nodes': n_nodes,
        'planted_overlap': 100.0 * sum(1 for h in held if h > 1) / n_nodes,
        'planted_communities': len(truth),
        'settings': [
            {
                'setting': dict(cm._key(row, names)),  # noqa: SLF001
                'sweep': run_dir.name,
                'seeds': len(chosen),
                'sweep_gt_omega_mean': float(row['gt_omega_mean']),
            },
        ],
        'selected': 0,
        'reselected': None,
        'at_selected': {
            'assigned_by_planted': _mean_dicts([assigned_by_planted(c, truth) for c in chosen]),
            'recovery': _mean_dicts(
                [{**rec.recovery(c, truth, n_nodes), **overlapping_memberships(c, truth)} for c in chosen],
            ),
            'communities': statistics.fmean(len(c) for c in chosen),
        },
    }


def merge(directory: Path, out: Path) -> int:
    """Gather one directory's per-graph files into one, sorted like the comparison files."""
    records = [json.loads(path.read_text()) for path in sorted(directory.glob('*.json'))]
    meta = json.loads((directory / 'META').read_text()) if (directory / 'META').exists() else {}
    payload = {**meta, 'graphs': sorted(records, key=lambda r: (r['mu'], r['planted_overlap'], r['stem']))}
    out.write_text(json.dumps(payload, indent=None, separators=(',', ':')) + '\n')
    print(f'Wrote {len(records)} graphs to {out}')
    return 0


def _measure_element(args: argparse.Namespace, found: dict[str, tuple[Path, ...]], mine: list[str]) -> None:
    """Measure, write, and report each graph of one array element, skipping any already written."""
    for stem in mine:
        out = args.out_dir / f'{stem}.json'
        if out.exists():
            print(f'{stem}: done already, {out}')
            continue
        if args.selected_only:
            record = measure_selected(stem, found[stem], args.data_dir)
        else:
            record = measure(stem, found[stem], args.data_dir, args.seed, with_ceiling=not args.no_ceiling)
        tmp = out.with_suffix('.part')
        tmp.write_text(json.dumps(record, indent=None, separators=(',', ':')) + '\n')
        tmp.replace(out)
        if args.selected_only:
            print(
                f'{stem}: selected {record["settings"][0]["setting"]}, assigned by planted count '
                f'{record["at_selected"]["assigned_by_planted"]}',
                flush=True,
            )
            continue
        s, r = record['settings'][record['selected']], record['settings'][record['reselected']]
        print(
            f'{stem}: {len(record["settings"])} settings. Selected omega {s["detected"]["omega"]:.4f} '
            f'(sweep {s["sweep_gt_omega_mean"]}), collapsed there {s["collapsed"]["omega"]:.4f}, '
            f're-selected collapsed {r["collapsed"]["omega"]:.4f}',
            flush=True,
        )


def main() -> int:
    """List, measure an array element's graphs, or merge."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--method', help="a method by its compare_methods name, e.g. 'ego-splitting' or 'CoDA'")
    parser.add_argument('--suite', help='a suite of compare_methods.SUITES, e.g. lfr50k-replicated')
    parser.add_argument(
        '--runs-dir',
        type=Path,
        action='append',
        default=None,
        help='a run root. Repeat it for each root holding some of the sweeps',
    )
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--list', action='store_true', help='print the graphs, numbered, and exit')
    parser.add_argument(
        '--element',
        type=int,
        default=None,
        help='1-based array element (default: $SLURM_ARRAY_TASK_ID)',
    )
    parser.add_argument('--per-task', type=int, default=1, help='graphs per element')
    parser.add_argument('--out-dir', type=Path, default=None, help='one JSON per graph')
    parser.add_argument('--seed', type=int, default=42, help="for the ceiling's random collapses")
    parser.add_argument('--no-ceiling', action='store_true', help="skip the planted cover's partition ceiling")
    parser.add_argument(
        '--selected-only',
        action='store_true',
        help="only the matched setting, from the sweeps' rows: no collapse, no ceiling",
    )
    parser.add_argument('--merge', type=Path, default=None, help='a directory of per-graph files to gather')
    parser.add_argument('--out', type=Path, default=None, help='the merged file (with --merge)')
    args = parser.parse_args()

    if args.merge:
        if args.out is None:
            parser.error('--merge needs --out')
        return merge(args.merge, args.out)
    if not (args.method and args.suite and args.runs_dir):
        parser.error('--method, --suite, and at least one --runs-dir are required')
    if args.suite not in cm.SUITES or args.method not in cm.SUITES[args.suite]['sweep']:
        parser.error(f'{args.method!r} has no sweeps in suite {args.suite!r}')
    found = graphs(args.runs_dir, args.suite, args.method)
    stems = list(found)
    if args.list:
        for i, stem in enumerate(stems, start=1):
            print(f'{i}\t{stem}\t{" ".join(d.name for d in found[stem])}')
        elements = -(-len(stems) // args.per_task)
        print(f'{len(stems)} graphs. At --per-task {args.per_task}: --array=1-{elements}', file=sys.stderr)
        return 0
    if args.out_dir is None:
        parser.error('--out-dir is required to measure')
    element = args.element or int(os.environ.get('SLURM_ARRAY_TASK_ID', '0'))
    if element < 1:
        parser.error('give --element or run as an array task')
    mine = stems[(element - 1) * args.per_task : element * args.per_task]
    prefetch(d for stem in mine for d in found[stem])  # one pass per archive
    if not mine:
        print(f'element {element}: no graphs (there are {len(stems)})')
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        'method': args.method,
        'suite': args.suite,
        'metrics': list(METRICS),
        'graphs_expected': len(stems),
        'random_collapses': ceil.RANDOM_COLLAPSES,
        'seed': args.seed,
        'ceiling': not (args.no_ceiling or args.selected_only),
        'selected_only': args.selected_only,
    }
    (args.out_dir / 'META').write_text(json.dumps(meta, indent=1) + '\n')
    _measure_element(args, found, mine)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
