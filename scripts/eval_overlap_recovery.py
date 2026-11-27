#!/usr/bin/env python3
"""Score detected overlap against recovered overlap, for every method with retained covers.

python scripts/eval_overlap_recovery.py --suite lfr-om2    # runs/overlap_recovery.json
python scripts/eval_overlap_recovery.py --suite lfr-om3    # ..._om3.json
python scripts/eval_overlap_recovery.py --suite sbm        # ..._sbm.json
python scripts/eval_overlap_recovery.py --suite lfr-om2-replicated --workers 10   # ten realisations

"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_ground_truth
from coverchecks.diagnostics import load_sweep_covers

# the flat baselines' result file and cover directory per suite
FLAT_COVERS: dict[str, dict[str, tuple[str, str]]] = {
    'lfr-om2': {
        'Leiden': ('lfr_leiden_baseline.json', 'lfr_leiden_baseline_covers'),
        'ego-splitting': ('lfr_egosplit.json', 'lfr_egosplit_covers'),
    },
    'lfr-om3': {'Leiden': ('om3_leiden_baseline.json', 'om3_leiden_baseline_covers')},
    'sbm': {
        'Leiden': ('sbm_leiden_baseline.json', 'sbm_leiden_baseline_covers'),
        'ego-splitting': ('sbm_egosplit.json', 'sbm_egosplit_covers'),
    },
}
QUANTITIES = ('detected_overlap_pct', 'node_precision', 'node_recall', 'membership_precision', 'membership_recall')


def _compare_methods() -> Any:
    spec = importlib.util.spec_from_file_location('compare_methods', Path(__file__).parent / 'compare_methods.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _held(cover: dict[Any, list[Any]]) -> dict[Any, set[Any]]:
    placed: dict[Any, set[Any]] = {}
    for community, members in cover.items():
        for node in members:
            placed.setdefault(node, set()).add(community)
    return placed


def _best_match(source: dict[Any, list[Any]], target: dict[Any, list[Any]]) -> dict[Any, set[Any]]:
    """Map each community of `source` to the members of its best-matching community of `target`."""
    target_sets = {c: set(m) for c, m in target.items()}
    by_node = _held(target)
    out = {}
    for community, members in source.items():
        counts: dict[Any, int] = {}
        for node in members:
            for other in by_node.get(node, ()):
                counts[other] = counts.get(other, 0) + 1
        if counts:
            best = max(sorted(counts, key=repr), key=lambda c: counts[c])
            out[community] = target_sets[best]
        else:
            out[community] = set()
    return out


def recovery(cover: dict[Any, list[Any]], truth: dict[Any, list[Any]], n_nodes: int) -> dict[str, float | None]:
    """Score one cover's detected overlap and the four recovery quantities against the planted one.

    Returns:
        Each of :data:`QUANTITIES`; a precision is None where the cover has nothing to be precise
        about, a recall None where nothing was planted.

    """
    detected, planted = _held(cover), _held(truth)
    found = {node for node, held in detected.items() if len(held) > 1}
    wanted = {node for node, held in planted.items() if len(held) > 1}
    hit = found & wanted
    forward, backward = _best_match(cover, truth), _best_match(truth, cover)
    memberships = [(node, c) for c, members in cover.items() for node in members]
    planted_memberships = [(node, t) for t, members in truth.items() for node in members]
    return {
        'detected_overlap_pct': 100.0 * len(found) / n_nodes,
        'node_precision': len(hit) / len(found) if found else None,
        'node_recall': len(hit) / len(wanted) if wanted else None,
        'membership_precision': (
            sum(1 for node, c in memberships if node in forward[c]) / len(memberships) if memberships else None
        ),
        'membership_recall': sum(1 for node, t in planted_memberships if node in backward[t])
        / len(planted_memberships),
    }


def _mean(records: list[dict[str, float | None]]) -> dict[str, float | None]:
    out = {}
    for quantity in QUANTITIES:
        values = [r[quantity] for r in records if r[quantity] is not None]
        out[quantity] = statistics.fmean(values) if values else None  # ty: ignore[invalid-argument-type]
    return out


def sweep_rows(run_dir: Path, method: str, truth: dict[Any, list[Any]], n_nodes: int) -> list[dict[str, Any]]:
    """Score every control-arm setting of one sweep, recovery averaged over its seeds."""
    rows = []
    for row in csv.DictReader((run_dir / 'results.csv').open()):
        if "'werw': 'none'" not in row.get('werw_arm', "'werw': 'none'"):
            continue
        # every node of a planted graph is in its planted cover
        covers = load_sweep_covers(
            cover_file(run_dir, row['combination_id']),
            {node for members in truth.values() for node in members},
        )
        records = [recovery(cover, truth, n_nodes) for cover in covers]
        rows.append(
            {
                'method': method,
                'setting': row['combination_id'],
                'seeds': len(covers),
                'gt_omega': float(row['gt_omega_mean']),
                **_mean(records),
            },
        )
    return rows


def flat_rows(  # noqa: PLR0913
    runs: Path,
    method: str,
    result: str,
    directory: str,
    stem: str,
    truth: dict[Any, list[Any]],
    n_nodes: int,
) -> list[dict[str, Any]]:
    """Score every setting of a one-seed baseline on one graph."""
    rows = []
    for row in json.loads((runs / result).read_text()):
        if row['stem'] != stem:
            continue
        path = runs / directory / stem / f'{row["combination_id"]}.json'
        if not path.exists():
            continue
        cover = {int(c): members for c, members in json.loads(path.read_text()).items()}
        rows.append(
            {
                'method': method,
                'setting': row['combination_id'],
                'seeds': 1,
                'gt_omega': float(row['gt_omega']),
                **recovery(cover, truth, n_nodes),
            },
        )
    return rows


def _replicated_graph(task: tuple[dict[str, tuple[Path, ...]], str]) -> dict[str, Any]:
    """Score one graph of a replicated suite: every method from its sweeps' covers, extended grids (`pext_`) too."""
    dirs, data_dir = task
    manifest = json.loads((dirs['OSLOM'][0] / 'manifest.json').read_text())
    stem = manifest['graph_label']
    truth = load_ground_truth(manifest['dataset'], data_dir)
    assert truth is not None
    n_nodes = len(_held(truth))
    rows = [
        row
        for method, directories in dirs.items()
        for directory in directories
        for row in sweep_rows(directory, method, truth, n_nodes)
    ]
    planted = _held(truth)
    return {
        'stem': stem,
        'planted_overlap': 100.0 * sum(1 for held in planted.values() if len(held) > 1) / n_nodes,
        'n_nodes': n_nodes,
        'rows': rows,
    }


def main() -> int:
    """Score every retained cover of one planted suite."""
    cm = _compare_methods()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    replicated = [f'{suite}-replicated' for suite in FLAT_COVERS]
    parser.add_argument('--suite', choices=sorted(FLAT_COVERS) + replicated, default='lfr-om2')
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()

    suite = cm.SUITES[args.suite]
    out = args.out or args.runs_dir / suite['out'].replace('method_comparison', 'overlap_recovery')
    graphs = []
    if args.suite in replicated:
        # every method from its own sweep
        by_method = {method: cm.by_graph(args.runs_dir, globs) for method, globs in suite['sweep'].items()}
        tasks = [
            ({method: stems[stem] for method, stems in by_method.items()}, args.data_dir)
            for stem in sorted(by_method['OSLOM'])
        ]
        prefetch(d for stems in by_method.values() for run_dirs in stems.values() for d in run_dirs)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for graph in pool.map(_replicated_graph, tasks):
                graph['mu'] = cm._mu(graph['stem'])  # noqa: SLF001
                graphs.append(graph)
        print(f'{args.suite}: {len(graphs)} graphs', flush=True)
    for run_dir in [] if args.suite in replicated else cm._run_dirs(args.runs_dir, suite['sweep']['OSLOM']):  # noqa: SLF001
        manifest = json.loads((run_dir / 'manifest.json').read_text())
        stem = manifest['graph_label']
        truth = load_ground_truth(manifest['dataset'], args.data_dir)
        assert truth is not None
        n_nodes = len(_held(truth))
        slpa_dir = args.runs_dir / stem
        rows = sweep_rows(run_dir, 'OSLOM', truth, n_nodes)
        rows += sweep_rows(slpa_dir, 'SLPA', truth, n_nodes) if (slpa_dir / 'results.csv').exists() else []
        for method, (result, directory) in FLAT_COVERS[args.suite].items():
            rows += flat_rows(args.runs_dir, method, result, directory, stem, truth, n_nodes)
        planted = _held(truth)
        graphs.append(
            {
                'stem': stem,
                'mu': cm._mu(stem),  # noqa: SLF001
                'planted_overlap': 100.0 * sum(1 for held in planted.values() if len(held) > 1) / n_nodes,
                'n_nodes': n_nodes,
                'rows': rows,
            },
        )
        print(f'  {stem:<26} {", ".join(sorted({r["method"] for r in rows}))}', flush=True)
    payload = {
        'suite': args.suite,
        'quantities': list(QUANTITIES),
        'graphs': sorted(graphs, key=lambda g: (g['mu'], g['planted_overlap'], g['stem'])),
    }
    out.write_text(json.dumps(payload, indent=None, separators=(',', ':')) + '\n')
    print(f'Wrote {len(graphs)} graphs to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
