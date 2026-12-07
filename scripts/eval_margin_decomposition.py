#!/usr/bin/env python3
"""Decompose OSLOM's margin over the partition baseline by each node's planted membership count.

python scripts/eval_margin_decomposition.py --out runs/margin_decomposition.json
python scripts/eval_margin_decomposition.py --replicated    # ten realizations, caps 2-5

"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.cover_store import find_cover, prefetch
from coverchecks.diagnostics import load_sweep_covers

SUITE = Path('data/lfr-benchmarks')

# ``(label, OSLOM run-directory prefix, Leiden result file, Leiden cover directory)`` per suite
ARMS = (
    ('om2', 'oslom_', 'lfr_leiden_baseline.json', 'lfr_leiden_baseline_covers'),
    ('om3', 'oslom_', 'om3_leiden_baseline.json', 'om3_leiden_baseline_covers'),
)


def _masks(cover: dict[Any, list[Any]], index: dict[Any, int]) -> np.ndarray:
    """Boolean node-by-community matrix for one cover."""
    matrix = np.zeros((len(index), len(cover)), dtype=np.int16)
    for column, members in enumerate(cover.values()):
        for node in members:
            row = index.get(node)
            if row is not None:
                matrix[row, column] = 1
    return matrix


def _agreement(detected: dict[Any, list[Any]], truth: dict[Any, list[Any]], index: dict[Any, int]) -> np.ndarray:
    """Per-node share of pairs with detected and planted agreeing on the number shared."""
    detected_shared = (a := _masks(detected, index)) @ a.T
    planted_shared = (b := _masks(truth, index)) @ b.T
    agree = detected_shared == planted_shared
    np.fill_diagonal(agree, val=False)
    return agree.sum(axis=1) / (len(index) - 1)


def _memberships(cover: dict[Any, list[Any]], index: dict[Any, int]) -> np.ndarray:
    """Return the number of communities the cover places each node in. Zero for a node it never placed."""
    held = np.zeros(len(index), dtype=np.int16)
    for members in cover.values():
        for node in members:
            row = index.get(node)
            if row is not None:
                held[row] += 1
    return held


def _best_oslom(run_dir: Path) -> dict[str, str] | None:
    """Return the OSLOM combination selected by the matched protocol on this graph."""
    results = run_dir / 'results.csv'
    if not results.exists():
        return None
    rows = [r for r in csv.DictReader(results.open()) if r.get('gt_omega_mean')]
    return max(rows, key=lambda r: float(r['gt_omega_mean'])) if rows else None


# ``(label, compare_methods suite)`` for the ten-realization reading: both methods from their sweeps, the
# partition baseline at five seeds (`pbase_*`, `pall_*`)
REPLICATED = (
    ('om2', 'lfr-om2-replicated'),
    ('om3', 'lfr-om3-replicated'),
    ('om4', 'lfr-om4-replicated'),
    ('om5', 'lfr-om5-replicated'),
)

# planted membership counts a node can carry, up to the highest cap measured
MEMBERSHIPS = range(1, 6)


def _compare_methods() -> Any:
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location('compare_methods', Path(__file__).parent / 'compare_methods.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_covers(run_dirs: tuple[Path, ...], nodes: list[Any]) -> list[dict[int, list[int]]] | None:
    """Return every seed's cover at the matched protocol's selection over the graph's sweeps, community -> nodes."""
    if not all((d / 'results.csv').exists() for d in run_dirs):
        return None
    best, run_dir = _compare_methods().selected_row(run_dirs)
    path = find_cover(run_dir, best['combination_id'])
    return load_sweep_covers(path, nodes) if path is not None else None


def _decompose_sweeps(label: str, suite: str, runs: Path) -> list[dict[str, Any]]:
    """As :func:`_decompose`, every realization, each method's selected covers averaged over its seeds."""
    cm = _compare_methods()
    sweeps = cm.SUITES[suite]['sweep']
    dirs = {method: cm.by_graph(runs, sweeps[method]) for method in ('OSLOM', 'Leiden')}
    prefetch(d for by_stem in dirs.values() for run_dirs in by_stem.values() for d in run_dirs)
    out = []
    for stem in sorted(dirs['OSLOM']):
        benchmark = load_lfr(SUITE / f'{stem}.json.gz')
        nodes = sorted(benchmark.graph.nodes())
        index = {node: i for i, node in enumerate(nodes)}
        truth = benchmark.ground_truth
        counts = np.zeros(len(nodes), dtype=np.int16)
        for members in truth.values():
            for node in members:
                if node in index:
                    counts[index[node]] += 1
        covers = {method: _seed_covers(dirs[method][stem], nodes) for method in ('Leiden', 'OSLOM')}
        if any(c is None for c in covers.values()):
            msg = f'{stem}: a selected cover is missing'
            raise FileNotFoundError(msg)
        scores = {
            method: (
                np.mean([_agreement(c, truth, index) for c in seeds], axis=0),  # ty: ignore[not-iterable]
                np.mean([_memberships(c, index) for c in seeds], axis=0),  # ty: ignore[not-iterable]
            )
            for method, seeds in covers.items()
        }
        for method, (per_node, held) in scores.items():
            row: dict[str, Any] = {'suite': label, 'stem': stem, 'method': method, 'planted_k': len(truth)}
            for memberships in MEMBERSHIPS:
                selected = counts == memberships
                if selected.sum():
                    row[f'agreement_m{memberships}'] = float(per_node[selected].mean())
                    row[f'memberships_m{memberships}'] = float(held[selected].mean())
                    row[f'nodes_m{memberships}'] = int(selected.sum())
            out.append(row)
    print(f'  {label}: {len(out) // 2} graphs', flush=True)
    return out


def _decompose(label: str, oslom_prefix: str, leiden_file: str, leiden_covers: str, runs: Path) -> list[dict[str, Any]]:
    """One row per graph per method, carrying the per-membership-count agreement."""
    leiden_rows: dict[str, list[dict[str, Any]]] = {}
    for row in json.loads((runs / leiden_file).read_text()):
        leiden_rows.setdefault(row['stem'], []).append(row)

    out = []
    for stem, rows in sorted(leiden_rows.items()):
        benchmark = load_lfr(SUITE / f'{stem}.json.gz')
        nodes = sorted(benchmark.graph.nodes())
        index = {node: i for i, node in enumerate(nodes)}
        truth = benchmark.ground_truth

        counts = np.zeros(len(nodes), dtype=np.int16)
        for members in truth.values():
            for node in members:
                if node in index:
                    counts[index[node]] += 1

        best_leiden = max(rows, key=lambda r: float(r['gt_omega']))
        cover_path = runs / leiden_covers / stem / f'{best_leiden["combination_id"]}.json'
        leiden_cover = {int(k): v for k, v in json.loads(cover_path.read_text()).items()}

        oslom_dir = runs / f'{oslom_prefix}{stem}'
        best_oslom = _best_oslom(oslom_dir)
        oslom_path = find_cover(oslom_dir, best_oslom['combination_id']) if best_oslom else None
        if oslom_path is None:
            continue
        oslom_seeds = load_sweep_covers(oslom_path, nodes)

        scores = {
            'Leiden': (_agreement(leiden_cover, truth, index), _memberships(leiden_cover, index)),
            'OSLOM': (
                np.mean([_agreement(c, truth, index) for c in oslom_seeds], axis=0),
                np.mean([_memberships(c, index) for c in oslom_seeds], axis=0),
            ),
        }
        for method, (per_node, held) in scores.items():
            row: dict[str, Any] = {'suite': label, 'stem': stem, 'method': method, 'planted_k': len(truth)}
            for memberships in MEMBERSHIPS:
                selected = counts == memberships
                if selected.sum():
                    row[f'agreement_m{memberships}'] = float(per_node[selected].mean())
                    row[f'memberships_m{memberships}'] = float(held[selected].mean())
                    row[f'nodes_m{memberships}'] = int(selected.sum())
            out.append(row)
        print(
            f'  {label} {stem:<26} Leiden {scores["Leiden"][0].mean():.4f}  OSLOM {scores["OSLOM"][0].mean():.4f}',
            flush=True,
        )
    return out


def _summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Node-weighted agreement per suite, per method, per membership count."""
    summary: dict[str, Any] = {}
    for suite in sorted({r['suite'] for r in rows}):
        for method in ('Leiden', 'OSLOM'):
            picked = [r for r in rows if r['suite'] == suite and r['method'] == method]
            for memberships in MEMBERSHIPS:
                count = f'nodes_m{memberships}'
                picked_rows = [r for r in picked if f'agreement_m{memberships}' in r]
                if not picked_rows:
                    continue
                total = sum(r[count] for r in picked_rows)
                summary.setdefault(suite, {}).setdefault(f'm{memberships}', {})[method] = {
                    'agreement': sum(r[f'agreement_m{memberships}'] * r[count] for r in picked_rows) / total,
                    'memberships': sum(r[f'memberships_m{memberships}'] * r[count] for r in picked_rows) / total,
                    'nodes': total,
                    'graphs': len(picked_rows),
                }
    for suite, groups in summary.items():
        for group, methods in groups.items():
            if {'Leiden', 'OSLOM'} <= set(methods):
                methods['margin'] = methods['OSLOM']['agreement'] - methods['Leiden']['agreement']
            summary[suite][group] = methods
    return summary


def main() -> int:
    """Decompose every suite and write the records."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--replicated', action='store_true', help='every realization, both methods from their sweeps')
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    if args.replicated:
        args.out = args.out or args.runs_dir / 'margin_decomposition_replicated.json'
        for label, suite in REPLICATED:
            print(f'--- {label} ---')
            rows.extend(_decompose_sweeps(label, suite, args.runs_dir))
    args.out = args.out or args.runs_dir / 'margin_decomposition.json'
    for label, prefix, leiden_file, leiden_covers in [] if args.replicated else ARMS:
        if not (args.runs_dir / leiden_file).exists():
            msg = f'{args.runs_dir / leiden_file} not found. Run scripts/eval_baselines.py with --keep-covers first'
            raise FileNotFoundError(msg)
        print(f'--- {label} ---')
        rows.extend(_decompose(label, prefix, leiden_file, leiden_covers, args.runs_dir))

    payload = {'rows': rows, 'summary': _summarise(rows)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))

    print()
    for suite, groups in payload['summary'].items():
        for group, methods in sorted(groups.items()):
            if 'margin' not in methods:
                continue
            print(
                f'{suite} {group}: agreement Leiden {methods["Leiden"]["agreement"]:.4f} '
                f'OSLOM {methods["OSLOM"]["agreement"]:.4f} ({methods["margin"]:+.4f})  |  '
                f'memberships held OSLOM {methods["OSLOM"]["memberships"]:.3f} '
                f'({methods["OSLOM"]["nodes"]} nodes)',
            )
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
