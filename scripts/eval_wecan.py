#!/usr/bin/env python3
"""Run WECAN on the weighted suite's first realisation: the producer of `runs/wlfr_wecan.json`.

    python scripts/eval_wecan.py --out runs/wlfr_wecan.json

Needs R with the WECAN package: `coverchecks/methods/wecan_setup.md`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.methods.wecan import wecan
from coverchecks.metrics.average_best_match_f1 import average_f1
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi

# the weighted suite's grid, as `runs/wlfr_wecan.json` records it
STEMS = [f'wlfr_mu{mu}_on{on}_om2' for mu in (30, 40, 50, 60) for on in (0, 100, 300, 500)]


def one_graph(stem: str, data_dir: Path) -> dict[str, object]:
    """Run WECAN on one graph and return the row in the deposited file's shape."""
    benchmark = load_lfr(data_dir / f'{stem}.json.gz')
    graph, planted = benchmark.graph, benchmark.ground_truth
    started = time.time()
    cover = wecan(graph, weight='weight', seed=42)
    seconds = round(time.time() - started, 1)
    memberships: dict[object, int] = {}
    for members in cover.values():
        for node in members:
            memberships[node] = memberships.get(node, 0) + 1
    covered = len(memberships)
    nodes = sorted(graph.nodes())
    return {
        'stem': stem,
        'mu': int(stem.split('_mu')[1].split('_', maxsplit=1)[0]) / 100,
        'seed': 42,
        'k': float(len(cover)),
        'overlap_pct': 100.0 * sum(1 for count in memberships.values() if count > 1) / covered if covered else 0.0,
        'planted_k': len(planted),
        'planted_overlap': int(stem.split('_on')[1].split('_', maxsplit=1)[0]) / 10,
        'covered': covered,
        'gt_f1': average_f1(cover, planted)['average_f1'],
        'gt_omega': omega_index(cover, planted, nodes),
        'gt_onmi': overlapping_nmi(cover, planted, nodes=nodes),
        'seconds': seconds,
    }


def main() -> int:
    """Run the 16 graphs and write the rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data-dir', type=Path, default=Path('data/lfr-benchmarks'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for stem in STEMS:
        row = one_graph(stem, args.data_dir)
        rows.append(row)
        print(
            f'{stem}: k={row["k"]:.0f} overlap={row["overlap_pct"]:.2f}% covered={row["covered"]} '
            f'omega={row["gt_omega"]:.4f} in {row["seconds"]}s',
            flush=True,
        )
    args.out.write_text(json.dumps(rows, indent=None, separators=(',', ':')) + '\n')
    print(f'wrote {len(rows)} rows to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
