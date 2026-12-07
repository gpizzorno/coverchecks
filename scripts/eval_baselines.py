#!/usr/bin/env python3
"""Score Leiden, ego-splitting, and CD-DAWN on a planted suite, for the method comparison.

python scripts/eval_baselines.py --index index.json   --out-prefix lfr_
python scripts/eval_baselines.py --index om3_index.json --out-prefix om3_

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks import LFR_DIR, SBM_DIR
from coverchecks.cluster.grid import combination_id
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.methods.cd_dawn import cd_dawn
from coverchecks.methods.ego_splitting import _leiden, ego_split
from coverchecks.metrics.average_best_match_f1 import average_f1
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi

# method -> (output file stem, the settings swept, the seeds run for each setting)
SUITES: dict[str, tuple[str, list[dict[str, Any]], list[int]]] = {
    'Leiden': (
        'leiden_baseline',
        [{'resolution': r} for r in (0.5, 1.0, 1.5, 2.0)],
        [42],
    ),
    'ego-splitting': (
        'egosplit',
        [
            {'local': local, 'min_community_size': floor, 'resolution': r}
            for local in ('components', 'leiden')
            for floor in (3, 10)
            for r in (0.5, 1.0, 1.5)
        ],
        [42],
    ),
    'CD-DAWN': (
        'cddawn',
        [{'rho0': rho, 'theta0': theta} for rho in (0.2, 0.3, 0.4) for theta in (0.3, 0.4, 0.5)],
        [42, 43, 44],
    ),
}


def _detect(method: str, graph: nx.Graph | nx.DiGraph, settings: dict[str, Any], seed: int) -> dict[int, list[Any]]:
    """Run one method at one setting.

    Arguments:
        method: Key of :data:`SUITES`.
        graph: The benchmark graph.
        settings: One entry from that method's grid.
        seed: Seed for the stochastic methods.

    Returns:
        Cover as community id -> members.

    """
    if method == 'Leiden':
        return dict(enumerate(_leiden(graph, settings['resolution'], seed)))
    if method == 'ego-splitting':
        return ego_split(graph, seed=seed, **settings)
    return cd_dawn(graph, seed=seed, **settings)


def _score(cover: dict[int, list[Any]], truth: dict[int, list[Any]], nodes: list[Any]) -> dict[str, float]:
    """Score one cover against the planted one.

    Arguments:
        cover: The detected cover.
        truth: The planted cover.
        nodes: Every node in the graph.

    Returns:
        The three accuracy columns read by the comparison.

    """
    return {
        'gt_omega': omega_index(cover, truth, nodes=nodes),
        'gt_onmi': overlapping_nmi(cover, truth, variant='max', nodes=nodes),
        'gt_f1': average_f1(cover, truth)['average_f1'],
    }


# suite directories searched for an index, in order
SUITE_DIRS = (LFR_DIR, SBM_DIR)


def _find_index(data_dir: Path, index: str) -> Path:
    """Locate a suite index in any of the benchmark directories.

    Arguments:
        data_dir: Root data directory.
        index: Index filename, e.g. `index.json` or `om3_index.json`.

    Returns:
        The path that exists.

    Raises:
        FileNotFoundError: naming every index that does exist, in every suite directory.

    """
    found = [data_dir / d / index for d in SUITE_DIRS if (data_dir / d / index).exists()]
    if len(found) > 1:
        listed = ', '.join(str(p) for p in found)
        msg = f'{index} is ambiguous—it exists in more than one suite directory: {listed}'
        raise FileNotFoundError(msg)
    if found:
        return found[0]
    available = sorted(
        f'{suite_dir}/{p.name}' for suite_dir in SUITE_DIRS for p in (data_dir / suite_dir).glob('*index.json')
    )
    msg = (
        f'{index} not found under {" or ".join(SUITE_DIRS)}. Build a suite first with '
        f'scripts/build_lfr.py or scripts/build_sbm.py. '
        f'Indexes present: {", ".join(available) or "<none>"}'
    )
    raise FileNotFoundError(msg)


def _suite(dataset: str | None, data_dir: Path, index: str) -> list[dict[str, Any]]:
    """Resolve the graphs to score: one registered dataset, or every graph in an LFR suite index.

    Arguments:
        dataset: A registered dataset name, or None to read the suite index.
        data_dir: Root data directory.
        index: Suite index filename, used only when `dataset` is None.

    Returns:
        One entry per graph. A single dataset carries none of a planted suite's descriptors--
        there is no requested mixing parameter and no planted overlap fraction--and those keys
        are absent rather than zero, because inventing 0.0 would put a made-up number into a
        column read by the comparison.

    Raises:
        FileNotFoundError: if the suite index does not exist.

    """
    if dataset:
        print(f'single dataset: {dataset}')
        return [{'stem': dataset, 'dataset': dataset}]
    index_path = _find_index(data_dir, index)
    suite = json.loads(index_path.read_text())
    print(f'{index_path}: {len(suite)} graphs')
    return suite


def _write_cover(
    root: Path,
    stem: str,
    cover: dict[int, list[Any]],
    params: dict[str, Any],
) -> str:
    """Write one cover beside the scores, and return the id that joins them.

    Arguments:
        root: directory for this method's covers.
        stem: the graph, which names the subdirectory.
        cover: community id -> members.
        params: the settings and seed that produced this cover.

    Returns:
        The 12-character id, to be recorded on the scored row.

    """
    identifier = combination_id(params)
    target = root / stem
    target.mkdir(parents=True, exist_ok=True)
    (target / f'{identifier}.json').write_text(json.dumps({str(cid): list(members) for cid, members in cover.items()}))
    return identifier


def main() -> int:
    """Run every method over every graph in the suite and write one JSON per method."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument(
        '--index',
        default='index.json',
        help="suite index written by build_lfr.py ('<prefix>index.json')",
    )
    parser.add_argument(
        '--dataset',
        default=None,
        help='score a single registered dataset instead of an LFR suite, e.g. '
        'email-eu-core. Its reference cover must be loadable by '
        'coverchecks.datasets.load_ground_truth',
    )
    parser.add_argument(
        '--out-prefix',
        default='lfr_',
        help='prepended to each output filename, e.g. om3_ -> om3_cddawn.json',
    )
    parser.add_argument('--methods', nargs='*', default=list(SUITES))
    parser.add_argument(
        '--keep-covers',
        action='store_true',
        help='write every detected cover under '
        'runs/<prefix><method>_covers/<stem>/<combination_id>.json and add '
        'that id to each scored row. Off by default, so the result files '
        'stay field for field the files already read by compare_methods.py.',
    )
    args = parser.parse_args()

    unknown = set(args.methods) - set(SUITES)
    if unknown:
        parser.error(f'unknown methods: {sorted(unknown)}. Choose from {sorted(SUITES)}')

    suite = _suite(args.dataset, Path(args.data_dir), args.index)

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        stem_out, grid, seeds = SUITES[method]
        rows: list[dict[str, Any]] = []
        cover_root = args.runs_dir / f'{args.out_prefix}{stem_out}_covers'
        for entry in suite:
            stem = entry['stem']
            name = entry.get('dataset', f'lfr:{stem}')
            graph = load_dataset(name, data_dir=args.data_dir)
            truth = load_ground_truth(name, data_dir=args.data_dir)
            if truth is None:
                msg = (
                    f'{name} has no reference cover, so there is nothing to score against. '
                    'Read it with the no-ground-truth diagnostics instead '
                    '(scripts/eval_diagnostics.py).'
                )
                raise RuntimeError(msg)
            nodes = list(graph.nodes())
            for settings in grid:
                for seed in seeds:
                    cover = _detect(method, graph, settings, seed)
                    row = {
                        'stem': stem,
                        **settings,
                        'k': float(len(cover)),
                        **_score(cover, truth, nodes),
                        'truth_k': len(truth),
                    }
                    if args.keep_covers:
                        # the id is derived from the settings and the seed together
                        row['combination_id'] = _write_cover(cover_root, stem, cover, {**settings, 'seed': seed})
                    if 'overlap_pct' in entry:
                        row['planted_overlap'] = float(entry['overlap_pct']) / 100.0
                        row['mu'] = float(entry['realised_mu'])
                        row['overlap_pct'] = float(entry['overlap_pct'])
                    if len(seeds) > 1:
                        row['seed'] = seed
                    rows.append(row)
            print(f'  {method:<14} {stem:<30} {len(grid) * len(seeds):>3} runs')
        out = args.runs_dir / f'{args.out_prefix}{stem_out}.json'
        out.write_text(json.dumps(rows, indent=1))
        kept = f', covers under {cover_root}' if args.keep_covers else ''
        print(f'{method}: wrote {len(rows)} rows to {out}{kept}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
