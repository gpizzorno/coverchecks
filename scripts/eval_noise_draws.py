#!/usr/bin/env python
"""Redraw the noise ladder of the validation protocol thirty times a level.

python scripts/eval_noise_draws.py

"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks import SBM_DIR
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.extended_modularity import modularity_eq
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.overlapping_modularity_density import modularity_density_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo
from coverchecks.validation import (
    NOISE_DRAWS,
    NOISE_LEVELS,
    NOISE_RESOLUTION,
    NOISE_TOLERANCE,
    assert_conserved,
    mean_and_error,
    noise_draws,
)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'runs'
LFR_DIR = ROOT / 'data' / 'lfr-benchmarks'
DBLP_DIR = ROOT / 'data' / 'dblp-k60x10d'
SEED = 42

# the planted families' ladders, ten realisations each (`coverchecks.report.sources.LADDER_FAMILIES`)
PLANTED = (
    'c9/qv_lfr_index.json',
    *(f'c9/qv_lfr_r{r:02d}_index.json' for r in range(1, 10)),
    'c9/qv_sbm_sbm_index.json',
    *(f'c9/qv_sbm_r{r:02d}_sbm_index.json' for r in range(1, 10)),
)
# measures
PLANTED_MEASURES = ('Q_ov', 'Q_dwo')
PARTITION_MEASURES = ('DQ', 'LQ')
# the other runs
OTHER = {
    'eq_ladders.json': ('EQ', 'Q_ov', 'Q_dwo'),
    'lazar_ladders.json': ('Lazar',),
    'logistic_ladders.json': ('Q_ov_logistic',),
    'qds_ladders.json': ('Q_ds_ov',),
}
# how closely draw 0 must reproduce a deposited score
REPRODUCED = 1e-9


def _lazar() -> Any:
    """Return the definition-exact Lázár implementation from `check_public_q_ov.py`, as `eval_lazar_ladders.py` does."""
    spec = importlib.util.spec_from_file_location('public_q_ov', Path(__file__).parent / 'check_public_q_ov.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['public_q_ov'] = module
    spec.loader.exec_module(module)
    return module.lazar


def measure_functions() -> dict[str, Any]:
    """Return every measure by the name the ladder files give it, called as each producer calls it."""
    lazar = _lazar()

    def lazar_undirected(graph: nx.Graph, cover: dict[Any, list[Any]]) -> float:
        undirected = nx.Graph(graph) if graph.is_directed() else graph
        return lazar(undirected, [list(members) for members in cover.values()])

    return {
        'Q_ov': modularity_ov,
        'Q_dwo': modularity_dwo,
        'DQ': directed_modularity,
        'LQ': linkrank_modularity,
        'EQ': modularity_eq,
        'Lazar': lazar_undirected,
        'Q_ds_ov': modularity_density_ov,
        'Q_ov_logistic': lambda graph, cover: modularity_ov(graph, cover, belonging='logistic'),
    }


def family_of(stem: str) -> str:
    """Name the family a stem belongs to, which decides where its graph is loaded from."""
    if stem.startswith('dblp'):
        return 'dblp'
    return 'sbm' if 'sbm' in stem else 'lfr'


def load(stem: str, dblp_dir: Path) -> tuple[nx.DiGraph, dict[Any, list[Any]]]:
    """Load one graph and its reference cover, as the ladder producers do."""
    family = family_of(stem)
    if family == 'dblp':
        from coverchecks.benchmarks.dblp import load_subsample  # noqa: PLC0415

        sample = load_subsample(dblp_dir / f'{stem}.json.gz')
        return sample.graph, sample.ground_truth
    if family == 'sbm':
        from coverchecks.benchmarks.sbm import load_sbm  # noqa: PLC0415

        benchmark = load_sbm(LFR_DIR.parent / SBM_DIR / f'{stem}.json.gz')
    else:
        from coverchecks.benchmarks.lfr import load_lfr  # noqa: PLC0415

        benchmark = load_lfr(LFR_DIR / f'{stem}.json.gz')
    return benchmark.graph, benchmark.ground_truth


def jobs() -> dict[str, dict[str, Any]]:
    """Collect, per graph, the measures to redraw and the deposited scores draw 0 must reproduce."""
    wanted: dict[str, dict[str, Any]] = {}

    def add(row: dict[str, Any], measures: tuple[str, ...], source: str) -> None:
        job = wanted.setdefault(
            row['stem'],
            {
                'stem': row['stem'],
                'requested_mu': row.get('requested_mu'),
                'overlap_pct': row.get('overlap_pct'),
                'measures': [],
                'deposited': {},
                'sources': [],
            },
        )
        job['sources'].append(source)
        for measure in measures:
            scores = {
                'truth': row['truth'][measure],
                **{str(rung['level']): rung[measure] for rung in row['noise'] if rung['level'] > 0},
            }
            if measure in job['deposited'] and job['deposited'][measure] != scores:
                msg = f'{row["stem"]}: {measure} is deposited with two different noise ladders ({source})'
                raise SystemExit(msg)
            job['deposited'][measure] = scores
            if measure not in job['measures']:
                job['measures'].append(measure)

    for name in PLANTED:
        for row in json.loads((RUNS / name).read_text()):
            partition = row['overlap_pct'] == 0
            add(row, (*PLANTED_MEASURES, *(PARTITION_MEASURES if partition else ())), name)
    for name, measures in OTHER.items():
        for row in json.loads((RUNS / name).read_text())['records']:
            add(row, measures, name)
    return wanted


def redraw(job: dict[str, Any], dblp_dir: Path, draws: int) -> dict[str, Any]:
    """Score one graph's noise ladder at every draw, and summarize each level."""
    functions = measure_functions()
    graph, truth = load(job['stem'], dblp_dir)
    nodes = sorted(graph.nodes())
    truth_scores = {measure: functions[measure](graph, truth) for measure in job['measures']}
    scores: dict[float, dict[str, list[float]]] = {}
    covers = []
    for level, _, cover in noise_draws(truth, nodes, NOISE_LEVELS, draws=draws, seed=SEED):
        covers.append(cover)
        at = scores.setdefault(level, {measure: [] for measure in job['measures']})
        for measure in job['measures']:
            at[measure].append(functions[measure](graph, cover))
    assert_conserved(job['stem'], 'noise', covers, truth)

    for measure, deposited in job['deposited'].items():
        mine = {'truth': truth_scores[measure], **{str(level): at[measure][0] for level, at in scores.items()}}
        for key, value in deposited.items():
            if not math.isclose(mine[key], value, rel_tol=REPRODUCED, abs_tol=REPRODUCED):
                msg = (
                    f'{job["stem"]}: draw 0 of {measure} at {key} is {mine[key]!r}, but the deposited ladder holds '
                    f'{value!r}; the graph, the cover or the measure is not the one the ladder was scored with'
                )
                raise ValueError(msg)

    noise = []
    for level, at in scores.items():
        rung: dict[str, Any] = {'level': level}
        for measure, values in at.items():
            mean, error = mean_and_error(values)
            rung[measure] = {'mean': mean, 'error': error, 'draws': values}
        noise.append(rung)
    return {
        'stem': job['stem'],
        'family': family_of(job['stem']),
        'requested_mu': job['requested_mu'],
        'overlap_pct': job['overlap_pct'],
        'truth': truth_scores,
        'noise': noise,
    }


def _redraw(arguments: tuple[dict[str, Any], Path, int]) -> dict[str, Any]:
    return redraw(*arguments)


def main() -> int:
    """Redraw every reported noise ladder and write the level means."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=RUNS / 'noise_draws.json')
    parser.add_argument('--dblp', type=Path, default=DBLP_DIR)
    parser.add_argument('--draws', type=int, default=NOISE_DRAWS)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    arguments = parser.parse_args()

    wanted = jobs()
    print(f'{len(wanted)} graphs, {arguments.draws} draws of {len(NOISE_LEVELS) - 1} levels each')
    tasks = [(job, arguments.dblp, arguments.draws) for job in wanted.values()]
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        records = list(pool.map(_redraw, tasks, chunksize=4))
    arguments.out.write_text(
        json.dumps(
            {
                'draws': arguments.draws,
                'seed': SEED,
                'levels': [level for level in NOISE_LEVELS if level > 0],
                'resolution': NOISE_RESOLUTION,
                'tolerance': NOISE_TOLERANCE,
                'reproduces': sorted({source for job in wanted.values() for source in job['sources']}),
                'records': records,
            },
            indent=None,
            separators=(',', ':'),
        )
        + '\n',
    )
    print(f'wrote {arguments.out} ({len(records)} graphs); draw 0 reproduces every deposited rung')
    return 0


if __name__ == '__main__':
    sys.exit(main())
