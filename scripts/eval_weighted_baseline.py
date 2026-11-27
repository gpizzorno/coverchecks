#!/usr/bin/env python3
"""Score Leiden on the weighted suite, with and without the weights, as the baseline of `tab:weight-arms`.

python scripts/eval_weighted_baseline.py [--out runs/wlfr_leiden_baseline.json]

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from coverchecks.benchmarks import load_lfr
from coverchecks.diagnostics import strip_weights
from coverchecks.methods.ego_splitting import _leiden
from coverchecks.scoring import _score_against_reference

# resolutions swept
RESOLUTIONS = (0.5, 1.0, 1.5, 2.0)

# seeds per setting
SEEDS = (42, 43, 44)

# both arms, in the order the result file records them
MODES = ('weighted', 'unweighted')


def _rows(path: Path) -> list[dict[str, Any]]:
    """Score every (mode, resolution, seed) cell of one graph."""
    benchmark = load_lfr(path)
    stem = path.name.removesuffix('.json.gz')
    nodes = sorted(benchmark.graph.nodes())
    unweighted = strip_weights(benchmark.graph)

    out = []
    for mode in MODES:
        graph = benchmark.graph if mode == 'weighted' else unweighted
        weight = 'weight' if mode == 'weighted' else None
        for resolution in RESOLUTIONS:
            for seed in SEEDS:
                cover = dict(enumerate(_leiden(graph, resolution, seed, weight)))
                scored = _score_against_reference(cover, benchmark.ground_truth, nodes)
                out.append(
                    {
                        'stem': stem,
                        'mu': int(stem.split('_')[1].removeprefix('mu')) / 100,
                        'mode': mode,
                        'resolution': resolution,
                        'seed': seed,
                        'k': len(cover),
                        'gt_f1': scored['f1'],
                        'gt_omega': scored['omega'],
                        'gt_onmi': scored['onmi'],
                        'planted_overlap': float(int(stem.split('_')[2].removeprefix('on')) / 10),
                    },
                )
    return out


def main() -> int:
    """Score both arms over the weighted suite and write the records."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=Path('data/lfr-benchmarks'))
    parser.add_argument('--out', type=Path, default=Path('runs/wlfr_leiden_baseline.json'))
    args = parser.parse_args()

    paths = sorted(args.data_dir.glob('wlfr_*.json.gz'))
    if not paths:
        msg = f'no wlfr_*.json.gz in {args.data_dir} -- build with python scripts/build_lfr.py --weighted --prefix wlfr'
        raise FileNotFoundError(msg)

    rows: list[dict[str, Any]] = []
    for path in paths:
        graph_rows = _rows(path)
        rows.extend(graph_rows)
        best = {mode: max(r['gt_omega'] for r in graph_rows if r['mode'] == mode) for mode in MODES}
        print(
            f'  {path.name.removesuffix(".json.gz"):<24} '
            f'weighted {best["weighted"]:.4f}  unweighted {best["unweighted"]:.4f}',
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))
    for mode in MODES:
        scores = [r['gt_omega'] for r in rows if r['mode'] == mode]
        print(f'{mode:>12}: mean gt_omega {sum(scores) / len(scores):.4f} over {len(scores)} runs')
    print(f'wrote {len(rows)} rows to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
