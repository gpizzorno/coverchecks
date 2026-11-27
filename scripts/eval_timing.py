#!/usr/bin/env python3
"""Measure each method's wall-clock time on a size ladder, under one controlled protocol.

    for n in 1000 2000 5000 10000 20000 50000; do   # one rung a call; the index keeps every rung
        python scripts/build_lfr.py --n-nodes $n --mu 0.3 --on-fraction 0.1 --prefix scale_
    done
    python scripts/eval_timing.py --out runs/timing.json

Everything that could differ between two rows is held fixed and recorded:

* one call at a time, never a pool
* one thread, set before any library is imported and recorded on every row
* one setting per method, the centre of the grid that method was swept over for the method comparison
* the same graphs for every method, loaded from disk rather than regenerated

"""

from __future__ import annotations

import os

_THREADS = os.environ.setdefault('OMP_NUM_THREADS', '1')
for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, _THREADS)

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, cast  # noqa: E402

import networkx as nx  # noqa: E402

from coverchecks.datasets import load_dataset  # noqa: E402
from coverchecks.methods import cpmd as cpmd_module  # noqa: E402
from coverchecks.methods import link_communities as link_module  # noqa: E402
from coverchecks.methods.cd_dawn import cd_dawn  # noqa: E402
from coverchecks.methods.coda import DEFAULT_K as CODA_DEFAULT_K  # noqa: E402
from coverchecks.methods.coda import coda  # noqa: E402
from coverchecks.methods.ego_splitting import _leiden, ego_split  # noqa: E402
from coverchecks.methods.infomap_detector import infomap_partition  # noqa: E402
from coverchecks.methods.oslom import oslom  # noqa: E402
from coverchecks.methods.slpa import slpa  # noqa: E402

# node counts in the ladder
LADDER = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000)

# fixed point in the suite's other two axes
LADDER_MU = 0.3
LADDER_ON_FRACTION = 0.1

# seconds before a single detector call is abandoned
DEFAULT_TIMEOUT = 3600

# one setting per method: the centre of the grid it was swept over for the comparison
SETTINGS: dict[str, dict[str, Any]] = {
    'OSLOM': {'threshold': 0.1, 'coverage': 0.5, 'runs': 10, 'higher_runs': 50},
    'SLPA': {
        'threshold': 0.1,
        'max_iterations': 20,
        'min_community_size': 10,
        'max_community_size': 150,
        'target_size_range': (30, 100),
        'use_dlpa_weights': False,
    },
    'Leiden': {'resolution': 1.0},
    'ego-splitting': {'local': 'components', 'resolution': 1.0, 'min_community_size': 3},
    'CD-DAWN': {'rho0': 0.3, 'theta0': 0.4},
    # the two deterministic methods at their documented defaults
    'CPMd': {'k_rule': 'no-giant'},
    'link communities': {'cut': 'density'},
    # CoDA at the stock driver's fixed K, its documented default
    'CoDA': {'k': CODA_DEFAULT_K, 'threads': 1},
    # Infomap at its documented defaults
    'Infomap': {'markov_time': 1.0, 'num_trials': 1},
}


def _call(method: str, graph: nx.DiGraph, seed: int, timeout: int) -> dict[int, list[Any]]:  # noqa: PLR0911
    """Run one detector at its fixed setting.

    Arguments:
        method: Key of :data:`SETTINGS`.
        graph: The benchmark graph, already loaded.
        seed: Seed for the stochastic methods; ignored by the deterministic ones.
        timeout: Passed to OSLOM, which enforces its own on the subprocess.

    Returns:
        The cover, discarded by the caller--only the clock is kept.

    """
    settings = SETTINGS[method]
    if method == 'OSLOM':
        return oslom(graph, weight=None, seed=seed, timeout=timeout, **settings)
    if method == 'SLPA':
        # `slpa` already returns community id -> members
        return slpa(graph, random_seed=seed, **settings)
    if method == 'Leiden':
        return dict(enumerate(_leiden(graph, settings['resolution'], seed)))
    if method == 'ego-splitting':
        return ego_split(graph, seed=seed, **settings)
    # both deterministic methods cache their expensive step on the graph object
    # so the cache is emptied first
    if method == 'CPMd':
        cpmd_module.clear_cache()
        return cpmd_module.cpmd_no_giant(graph)
    if method == 'link communities':
        link_module.clear_cache()
        return link_module.link_communities(graph, cut=settings['cut'])
    if method == 'CoDA':
        return coda(graph, settings['k'], seed=seed, timeout=timeout)
    if method == 'Infomap':
        return infomap_partition(graph, seed=seed, **settings)
    return cd_dawn(graph, seed=seed, **settings)


def _timed(method: str, graph: nx.DiGraph, seed: int, timeout: int) -> tuple[float, int | None]:
    """Time one detector call, abandoning it at `timeout` seconds.

    Arguments:
        method: Key of :data:`SETTINGS`.
        graph: The benchmark graph.
        seed: Seed for the stochastic methods.
        timeout: Seconds before the call is abandoned.

    Returns:
        `(seconds, k)`, where `k` is the community count, or None if the call timed out.

    """

    def _expired(_signum: int, _frame: object) -> None:
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, _expired)
    signal.setitimer(signal.ITIMER_REAL, timeout + 60)
    started = time.perf_counter()
    try:
        cover = _call(method, graph, seed, timeout)
    except (TimeoutError, subprocess.TimeoutExpired):
        return time.perf_counter() - started, None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    return time.perf_counter() - started, len(cover)


def _stem(n_nodes: int, prefix: str) -> str:
    """Return the benchmark stem for one rung, matching `build_lfr.py`'s naming."""
    on = round(LADDER_ON_FRACTION * n_nodes)
    return f'{prefix}lfr_mu{round(LADDER_MU * 100):02d}_on{on}_om2'


def _done(rows: list[dict[str, Any]], timeout: int) -> set[tuple[str, int, int]]:
    """Return the `(method, n_nodes, seed)` cells `--resume` should skip.

    Arguments:
        rows: the rows already in the output file.
        timeout: the ceiling this run will use.

    Returns:
        The `(method, n_nodes, seed)` cells to skip.

    """
    return {
        (row['method'], row['n_nodes'], row['seed'])
        for row in rows
        if not (row.get('timed_out') and row.get('timeout', timeout) < timeout)
    }


def _retryable(rows: list[dict[str, Any]], timeout: int) -> list[dict[str, Any]]:
    """Drop rows that timed out below the current ceiling, so a retry can replace them."""
    keep = [r for r in rows if not (r.get('timed_out') and r.get('timeout', timeout) < timeout)]
    dropped = len(rows) - len(keep)
    if dropped:
        print(f'  {dropped} cell(s) timed out below the new {timeout}s ceiling and will be retried')
    return keep


def main() -> int:
    """Time every method on every rung and write the rows as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out', type=Path, default=Path('runs/timing.json'))
    parser.add_argument('--prefix', default='scale_', help='stem prefix used when the ladder was generated')
    parser.add_argument(
        '--methods',
        nargs='*',
        default=list(SETTINGS),
        help='subset to run, for splitting the ladder across jobs',
    )
    parser.add_argument('--sizes', type=int, nargs='*', default=list(LADDER))
    parser.add_argument('--seeds', type=int, nargs='*', default=[42, 43, 44])
    parser.add_argument('--timeout', type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        '--large',
        action='store_true',
        help='load the rungs from data/lfr-large (lfr-large:<stem>), where the '
        '100,000-500,000-node and density rungs live',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='keep rows already in --out and run only the missing cells',
    )
    parser.add_argument(
        '--settings',
        type=json.loads,
        default=None,
        help='a JSON object merged over the setting of every method timed, e.g. '
        '\'{"local": "leiden", "resolution": 150, "min_community_size": 10}\'; each row records the '
        'setting it ran at. For timing a method where the matched protocol selects it, '
        'not the documented default the tables report',
    )
    args = parser.parse_args()

    unknown = set(args.methods) - set(SETTINGS)
    if unknown:
        parser.error(f'unknown methods: {sorted(unknown)}; choose from {sorted(SETTINGS)}')
    if args.settings:
        # one file per override (`--out`): `--resume` keys a cell by method, size and seed, not by setting
        for method in args.methods:
            SETTINGS[method] = {**SETTINGS[method], **args.settings}

    rows: list[dict[str, Any]] = []
    if args.resume and args.out.exists():
        rows = json.loads(args.out.read_text())
        print(f'resuming: {len(rows)} rows already in {args.out}')
        rows = _retryable(rows, args.timeout)
    recorded = _done(rows, args.timeout)

    host = {
        'machine': platform.machine(),
        'system': platform.system(),
        'python': platform.python_version(),
        'threads': os.environ.get('OMP_NUM_THREADS'),
    }
    print(f'host: {host}')

    for n_nodes in args.sizes:
        stem = _stem(n_nodes, args.prefix)
        graph = cast(
            'nx.DiGraph',
            load_dataset(f'{"lfr-large" if args.large else "lfr"}:{stem}', data_dir=args.data_dir),
        )
        print(f'\n{stem}: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges')
        for method in args.methods:
            for seed in args.seeds:
                if (method, n_nodes, seed) in recorded:
                    continue
                seconds, k = _timed(method, graph, seed, args.timeout)
                rows.append(
                    {
                        'method': method,
                        'stem': stem,
                        'n_nodes': graph.number_of_nodes(),
                        'n_edges': graph.number_of_edges(),
                        'seed': seed,
                        'seconds': round(seconds, 3),
                        'k': k,
                        'timed_out': k is None,
                        'timeout': args.timeout,
                        'settings': {
                            key: list(value) if isinstance(value, tuple) else value
                            for key, value in SETTINGS[method].items()
                        },
                        **host,
                    },
                )
                mark = f'TIMED OUT at {args.timeout}s' if k is None else f'{seconds:9.2f}s  k={k}'
                print(f'  {method:14} seed {seed}  {mark}')
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(rows, indent=1))

    print(f'\nWrote {len(rows)} rows to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
