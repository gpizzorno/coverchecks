#!/usr/bin/env python3
"""Measure each quality measure's resolution limit on a ring of cliques.

    python scripts/resolution_limit.py [--out runs/resolution_limit.json]

The test from Fortunato & Barthelemy (2007): build a ring of `n` identical 4-cliques joined by
single reciprocal edges, and ask whether a measure scores the true cover--one community per
clique--above the cover that has fused adjacent cliques in pairs. The merged cover is strictly
worse as a description of the graph, so a measure that prefers it has a resolution limit.

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from coverchecks.benchmarks.ring import CLIQUE_SIZE, pairwise_merged, ring_of_cliques
from coverchecks.metrics.constant_potts_model import cpm_components, cpm_truth_window
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo

# ring sizes
SIZES = (4, 6, 8, 10, 12, 14, 16, 20, 24, 30)

MEASURES = {
    'Q_ov': modularity_ov,
    'Q_dwo': modularity_dwo,
    'DQ': directed_modularity,
    'LQ': linkrank_modularity,
}


def evaluate(n_cliques: int, clique_size: int = CLIQUE_SIZE) -> dict[str, Any]:
    """Score the true and pairwise-merged covers of one ring.

    Arguments:
        n_cliques: cliques in the ring.
        clique_size: nodes per clique.

    Returns:
        One record: the ring's size, both covers' scores, and whether each measure holds.

    """
    graph, truth = ring_of_cliques(n_cliques, clique_size)
    merged = pairwise_merged(truth)

    truth_scores = {name: measure(graph, truth) for name, measure in MEASURES.items()}
    merged_scores = {name: measure(graph, merged) for name, measure in MEASURES.items()}
    return {
        'n_cliques': n_cliques,
        'clique_size': clique_size,
        'n_nodes': graph.number_of_nodes(),
        'n_edges': graph.number_of_edges(),
        'truth': truth_scores,
        'merged': merged_scores,
        'holds': {name: truth_scores[name] > merged_scores[name] for name in MEASURES},
        'fails': {name: merged_scores[name] > truth_scores[name] for name in MEASURES},
        'margin': {name: merged_scores[name] - truth_scores[name] for name in MEASURES},
        'cpm_resolution_min': cpm_truth_window(cpm_components(graph, truth), [cpm_components(graph, merged)])[0],
    }


def main() -> int:
    """Sweep the ring sizes and write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=list(SIZES))
    parser.add_argument('--clique-size', type=int, default=CLIQUE_SIZE)
    parser.add_argument('--out', type=Path, default=Path('runs/resolution_limit.json'))
    args = parser.parse_args()

    records = [evaluate(n, args.clique_size) for n in sorted(args.sizes)]

    width = max(len(name) for name in MEASURES)
    print(f'ring of {args.clique_size}-cliques: ok = truth wins, tie = exactly equal, FAIL = the merged cover wins\n')
    print('  n  ' + ' '.join(f'{name:>{width + 2}}' for name in MEASURES))
    for record in records:
        cells = ['ok' if record['holds'][name] else ('FAIL' if record['fails'][name] else 'tie') for name in MEASURES]
        print(f'{record["n_cliques"]:>3}  ' + ' '.join(f'{c:>{width + 2}}' for c in cells))

    print()
    for name in MEASURES:
        failures = [r['n_cliques'] for r in records if r['fails'][name]]
        ties = [r['n_cliques'] for r in records if not r['holds'][name] and not r['fails'][name]]
        note = f'  {name:<6} ' + (f'first failure at n = {failures[0]}' if failures else 'holds throughout')
        if ties:
            note += f'. Exactly indifferent at n = {", ".join(map(str, ties))}'
        print(note)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=1) + '\n')
    print(f'\nWrote {len(records)} rings to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
