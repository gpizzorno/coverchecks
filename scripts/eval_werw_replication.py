#!/usr/bin/env python3
"""Replicate De Meo et al.'s WERW-Kpath result for OSLOM under their own conditions.

    python scripts/eval_werw_replication.py --gamma 2 --beta 1 --k 20 --sizes B --mu 0.6 \
        --out runs/c10/werw_g2_b1_k20_B_mu60.json

De Meo et al. (2013, pp. 24-25, Table 4) report OSLOM's gain on undirected, non-overlapping LFR
graphs scored with Danon et al.'s NMI: its only extremely significant NMI gain is at mu = 0.6, in all four
(gamma, beta) configurations (p. 25). This runs their design:

* graphs: `coverchecks.benchmarks.lfr_undirected`, N = 1000, (gamma, beta) in {(2,1), (2,2), (3,1), (3,2)},
  <k> in {15, 20, 25}, mu 0.1-0.6 (their configuration, p. 24); k_max 50 and community sizes 10-50
  (S) or 20-100 (B) from Lancichinetti and Fortunato (2009, p. 056117-6), since De Meo et al. give
  neither; ten realizations per cell (theirs is not stated);
* weights: WERW-Kpath with kappa = 20 (p. 24), walks started at vertices "chosen uniformly at random"
  (Algorithm 2), rho = |E| (they set rho "= O(|E|)"); the reinforced walk they publish (`werw`) and the
  uniform reading tested separately (`werw_u`);
* control: every weight 1 (`constant`). A WERW arm runs OSLOM weighted (`-w`) and `none` runs it
  unweighted (`-uw`), so a gain over `none` measures the flag as well as the weights. WERW's own
  contribution is therefore its gain over `constant`, not over `none`;
* detection: OSLOM at its defaults, ten runs (seeds) per graph and arm, as their "10 runs of each
  algorithm"; the same seeds in every arm, so each realization gives ten paired differences;
* scoring: Danon et al.'s NMI exactly as defined by their Eq. 11 (`nmi_danon`), the same with OSLOM's
  unassigned nodes counted as singletons (`nmi_danon_homeless`), and the project's own Omega, F1, and
  NMI_max; significance as theirs, a t-test at p < 0.001 over the ten runs (df = 9, paired in this script).

Binary: the graphs are undirected, and `coverchecks.methods.oslom` runs them with `oslom_undir`, each edge once. Through
`oslom_dir`, as two arcs per edge, `-uw` invents overlap, so every gain would be measured against a broken
baseline.

"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import networkx as nx
from scipy import stats

from coverchecks.benchmarks.lfr_undirected import generate_lfr_undirected
from coverchecks.methods.oslom import binary_for, oslom
from coverchecks.metrics.normalized_mutual_information import danon_nmi
from coverchecks.scoring import _score_against_reference
from coverchecks.werw import weighted_by_werw

SIZES = {'S': (10, 50), 'B': (20, 100)}
# WERW arm -> WERW `reinforce`
WERW_ARMS: dict[str, bool] = {'werw': True, 'werw_u': False}
# every arm, in the order run
ARMS: tuple[str, ...] = ('none', 'constant', *WERW_ARMS)
KAPPA = 20
SEEDS = tuple(range(42, 52))
REALISATIONS = tuple(range(10))
SIGNIFICANCE = 0.001


def graph_seed(realisation: int) -> int:
    """Return a realization's graph seed: 42 for realization 0, 1000 + r for replicate r, as in every planted suite."""
    return 42 if realisation == 0 else 1000 + realisation


def score(cover: dict[int, list[Any]], truth: dict[int, list[Any]], nodes: list[Any]) -> dict[str, float]:
    """Return every accuracy figure for one detected cover."""
    placed = {node for members in cover.values() for node in members}
    with_homeless = {**cover, **{f'homeless{n}': [n] for n in nodes if n not in placed}}
    return {
        'nmi_danon': danon_nmi(truth, cover),
        'nmi_danon_homeless': danon_nmi(truth, with_homeless),
        **_score_against_reference(cover, truth, nodes),
        'k': len(cover),
        'unassigned': len(nodes) - len(placed),
    }


def _weight_contrast(graph: Any, truth: dict[int, list[Any]]) -> float:
    label = {node: c for c, members in truth.items() for node in members}
    inside = [d['weight'] for u, v, d in graph.edges(data=True) if label[u] == label[v]]
    across = [d['weight'] for u, v, d in graph.edges(data=True) if label[u] != label[v]]
    return statistics.fmean(inside) / statistics.fmean(across) if inside and across else float('nan')


def _arm_graph(graph: Any, arm: str, seed: int) -> tuple[Any, str | None]:
    """Return the graph read by OSLOM in an arm, and the weight attribute it reads (None: `-uw`)."""
    if arm == 'none':
        return graph, None
    if arm == 'constant':
        target = graph.copy()
        for _, _, data in target.edges(data=True):
            data['weight'] = 1.0
        return target, 'weight'
    return weighted_by_werw(
        graph,
        attribute='weight',
        kappa=KAPPA,
        walks=graph.number_of_edges(),
        source='uniform',
        reinforce=WERW_ARMS[arm],
        seed=seed,
    ), 'weight'


def run_graph(  # noqa: PLR0913
    cell: dict[str, Any],
    mu: float,
    realisation: int,
    seeds: tuple[int, ...],
    timeout: int,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate one graph and run every arm over every seed, or only the arms missing from `record`."""
    low, high = SIZES[cell['sizes']]
    seed = graph_seed(realisation)
    benchmark = generate_lfr_undirected(
        tau1=cell['gamma'],
        tau2=cell['beta'],
        mu=mu,
        average_degree=cell['k'],
        min_community=low,
        max_community=high,
        seed=seed,
    )
    graph = benchmark.graph.to_undirected(reciprocal=True)
    truth, nodes = benchmark.ground_truth, sorted(graph.nodes())
    binary = binary_for(graph).name
    if record is None:
        record = {
            'mu': mu,
            'realisation': realisation,
            'graph_seed': seed,
            'oslom_binary': binary,
            'stats': benchmark.describe(),
            'arms': {},
        }
    elif record.get('oslom_binary', 'oslom_dir') != binary:
        msg = f'mu {mu} r{realisation}: recorded with {record.get("oslom_binary", "oslom_dir")}, not {binary}'
        raise ValueError(msg)
    elif json.loads(json.dumps(benchmark.describe())) != record['stats']:
        # a new arm is only paired with the old ones if it runs on the same graph
        msg = f'mu {mu} r{realisation}: the regenerated graph is not the one recorded'
        raise ValueError(msg)
    for arm in ARMS:
        if arm in record['arms']:
            continue
        target, weight = _arm_graph(graph, arm, seed)
        if arm in WERW_ARMS:
            record.setdefault('weight_contrast', {})[arm] = _weight_contrast(target, truth)
        started = time.time()
        record['arms'][arm] = [
            {'seed': s, **score(oslom(target, weight=weight, seed=s, timeout=timeout), truth, nodes)} for s in seeds
        ]
        record.setdefault('seconds', {})[arm] = round(time.time() - started, 1)
    return record


def paired_test(record: dict[str, Any], arm: str, metric: str = 'nmi_danon', base: str = 'none') -> dict[str, float]:
    """Run De Meo et al.'s test on one graph: the arm against a baseline arm over the paired seeds."""
    reference = [row[metric] for row in record['arms'][base]]
    other = [row[metric] for row in record['arms'][arm]]
    diffs = [o - b for o, b in zip(other, reference, strict=True)]
    mean = statistics.fmean(diffs)
    # a constant difference has no variance to test
    constant = all(d == diffs[0] for d in diffs)
    p = (0.0 if mean else 1.0) if constant else float(stats.ttest_rel(other, reference).pvalue)
    return {
        'mean_gain': mean,
        'p': p,
        'significant_gain': bool(p < SIGNIFICANCE and mean > 0),
        'significant_loss': bool(p < SIGNIFICANCE and mean < 0),
    }


# (arm, baseline) pairs to be used in summary tests
COMPARISONS: tuple[tuple[str, str], ...] = (
    ('constant', 'none'),
    *((arm, 'none') for arm in WERW_ARMS),
    *((arm, 'constant') for arm in WERW_ARMS),
)


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize per mu and arm: mean NMI over realizations and seeds, and the count of graphs gaining significantly."""
    summary: dict[str, Any] = {}
    for mu in sorted({r['mu'] for r in records}):
        rows = [r for r in records if r['mu'] == mu]
        arms = [arm for arm in ARMS if all(arm in r['arms'] for r in rows)]
        tests = {
            (arm, base): [paired_test(r, arm, base=base) for r in rows]
            for arm, base in COMPARISONS
            if arm in arms and base in arms
        }
        summary[f'{mu:g}'] = {
            'graphs': len(rows),
            'realised_mu': statistics.fmean(r['stats']['realised_mu'] for r in rows),
            **{
                arm: {
                    'nmi_danon': statistics.fmean(s['nmi_danon'] for r in rows for s in r['arms'][arm]),
                    'omega': statistics.fmean(s['omega'] for r in rows for s in r['arms'][arm]),
                }
                for arm in arms
            },
            **{
                f'{arm}_vs_{base}': {
                    'significant_gains': sum(t['significant_gain'] for t in results),
                    'significant_losses': sum(t['significant_loss'] for t in results),
                    'mean_gain': statistics.fmean(t['mean_gain'] for t in results),
                }
                for (arm, base), results in tests.items()
            },
        }
    return summary


def _gains(record: dict[str, Any]) -> dict[str, float]:
    return {f'{arm}-{base}': round(paired_test(record, arm, base=base)['mean_gain'], 4) for arm, base in COMPARISONS}


def main() -> int:
    """Add any arm missing from a recorded graph, run the graphs not yet recorded, then write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--gamma', type=float, required=True)
    parser.add_argument('--beta', type=float, required=True)
    parser.add_argument('--k', type=float, required=True, help='average degree')
    parser.add_argument('--sizes', choices=sorted(SIZES), required=True)
    parser.add_argument('--mu', type=float, nargs='+', required=True)
    parser.add_argument('--realisations', type=int, nargs='+', default=list(REALISATIONS))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--timeout', type=int, default=14400, help='per OSLOM call, seconds')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    cell = {'gamma': args.gamma, 'beta': args.beta, 'k': args.k, 'sizes': args.sizes}
    payload: dict[str, Any] = (
        json.loads(args.out.read_text()) if args.out.exists() else {'cell': cell, 'kappa': KAPPA, 'records': []}
    )
    if payload['cell'] != cell:
        parser.error(f'{args.out} holds cell {payload["cell"]}, not {cell}')
    # a record without the key was made with oslom_dir
    binary = binary_for(nx.Graph([(0, 1)])).name
    written = {r.get('oslom_binary', 'oslom_dir') for r in payload['records']} - {binary}
    if written:
        parser.error(
            f'{args.out} was written with {", ".join(sorted(written))}, and this run uses '
            f'{binary}. Write it to a new --out',
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def write(record: dict[str, Any], note: str) -> None:
        payload['summary'] = summarise(payload['records'])
        args.out.write_text(json.dumps(payload, indent=1) + '\n')
        print(
            f'mu {record["mu"]} r{record["realisation"]}: {note}'
            f'realized mu {record["stats"]["realised_mu"]:.3f}, NMI gain {_gains(record)}',
            flush=True,
        )

    for record in payload['records']:
        missing = [arm for arm in ARMS if arm not in record['arms']]
        if missing:
            # the recorded seeds, not --seeds: the new arm must pair with the arms already run
            seeds = tuple(row['seed'] for row in record['arms']['none'])
            run_graph(cell, record['mu'], record['realisation'], seeds, args.timeout, record=record)
            write(record, f'added {", ".join(missing)}; ')
    done = {(r['mu'], r['realisation']) for r in payload['records']}
    for mu in args.mu:
        for realisation in args.realisations:
            if (mu, realisation) in done:
                continue
            record = run_graph(cell, mu, realisation, tuple(args.seeds), args.timeout)
            payload['records'].append(record)
            write(record, '')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
