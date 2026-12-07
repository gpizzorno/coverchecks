#!/usr/bin/env python3
"""Compare the CD-DAWN reimplementation with its authors' binary.

python scripts/validate_cd_dawn.py --binary-dir BUILD          # runs/cd_dawn_program.json

"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

import coverchecks.methods.cd_dawn as reimplementation  # noqa: E402
from coverchecks.benchmarks.lfr import load_lfr  # noqa: E402
from coverchecks.scoring import _score_against_reference  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Generator

SUITE = ROOT / 'data' / 'lfr-benchmarks'
# the settings used to compare the covers: the published default first, then three others of the pooled grid
IDENTITY_SETTINGS: tuple[tuple[float, float], ...] = ((0.30, 0.40), (0.10, 0.20), (0.20, 0.30), (0.50, 0.50))
# sequences of merge draws shared by the two for the cover comparison
IDENTITY_SEQUENCES = (1, 7, 12345)
SCORE_SEQUENCES = (1, 2, 3, 4, 5)
# the reimplementation's pooled grid (`scripts/make_battery_configs.py`, `CD_DAWN_POOLED_ARMS`)
GRID = tuple((rho0, theta0) for rho0 in (0.1, 0.2, 0.3, 0.4, 0.5) for theta0 in (0.1, 0.2, 0.3, 0.4, 0.5))
# the variants of the reimplementation run in the cover comparison
VARIANTS = ('published', 'program rule', 'program rule, single precision')

single = np.float32


class Sequence:
    """The generator of `scripts/cd_dawn_rand_shim.cpp`, so the reimplementation makes the binary's draws."""

    def __init__(self, seed: int) -> None:
        """Start the sequence given to the binary by `CDDAWN_SEQ_SEED=seed`."""
        self.state = seed

    def randrange(self, n: int) -> int:
        """Return the next draw, as the binary's `rand() % n`."""
        self.state = (self.state * 1103515245 + 12345) % 2147483648
        return (self.state >> 8) % n


def _binary_proximity(cache: Any, u: Any, v: Any, real: type = float) -> Any:
    """Return the proximity computed by the binary where a direction has no shared intermediary, in `real`."""

    def side(a: Any, b: Any) -> tuple[bool, Any]:
        shared = set(cache.out[a]) & set(cache.inn[b])
        strength = real(sum(cache.s_out[k] for k in shared))
        if strength:
            first = real(real(sum(cache.w(a, k) for k in shared) + cache.w(a, b)) / real(cache.s_out[a]))
            return True, real(real(first + real(real(sum(cache.w(k, b) for k in shared)) / strength)) / real(2))
        return False, (real(real(cache.w(a, b)) / real(cache.s_out[a])) if cache.w(a, b) else real(0))

    has_u, value_u = side(u, v)
    has_v, value_v = side(v, u)
    if not has_u and not has_v:
        return max(value_u, value_v)
    return max(value_u if has_u else real(0), value_v if has_v else real(0))


def _expansion(real: type) -> Any:
    def expansion_set(cache: Any, node: Any, rho0: float) -> tuple[dict[Any, Any], set[Any]]:
        proximities = {other: _binary_proximity(cache, node, other, real) for other in cache.second_neighbourhood(node)}
        if not proximities:
            return proximities, set()
        strongest = max(proximities.values())
        return proximities, {o for o, value in proximities.items() if value > real(rho0) or value >= strongest}

    return expansion_set


def _overlap_single(cache: Any, first: set[Any], second: set[Any]) -> Any:
    """Equation 6 computed like `coverchecks.methods.cd_dawn._overlap`, with the quotient in single precision."""
    smaller = min(sum(cache.strength[n] for n in first), sum(cache.strength[n] for n in second))
    if not smaller:
        return single(0)
    inner, outer = (first, second) if len(first) <= len(second) else (second, first)
    total = 0.0
    for node in inner:
        total += sum(w for other, w in cache.out[node].items() if other in outer)
        total += sum(w for other, w in cache.inn[node].items() if other in outer)
    return single(single(total) / single(smaller))


@contextlib.contextmanager
def _variant(name: str, sequence: int) -> Generator[None, None, None]:
    """Run `coverchecks.methods.cd_dawn` as one of :data:`VARIANTS`, its merges drawn from a shared sequence, then restore it."""
    module = reimplementation
    saved = module._group_by_membership, module.random, module._expansion_set, module._overlap  # noqa: SLF001
    group = module._group_by_membership  # noqa: SLF001

    class _Random:
        @staticmethod
        def Random(_seed: int) -> Sequence:  # noqa: N802 -- stands in for the `random` module
            return Sequence(sequence)

    module._group_by_membership = lambda membership: dict(sorted(group(membership).items()))  # noqa: SLF001  # ty: ignore[invalid-assignment]
    module.random = _Random  # ty: ignore[invalid-assignment]
    if name != VARIANTS[0]:
        module._expansion_set = _expansion(single if name == VARIANTS[2] else float)  # noqa: SLF001
    if name == VARIANTS[2]:
        module._overlap = _overlap_single  # noqa: SLF001  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        (module._group_by_membership, module.random, module._expansion_set, module._overlap) = saved  # noqa: SLF001


def reimplemented(  # noqa: PLR0913
    graph: nx.DiGraph,
    rho0: float,
    theta0: float,
    *,
    weighted: bool,
    variant: str,
    sequence: int,
) -> list[tuple[Any, ...]]:
    """Return the reimplementation's cover under a variant and a shared sequence of merge draws, in canonical form."""
    with _variant(variant, sequence):
        cover = reimplementation.cd_dawn(
            graph,
            rho0=rho0,
            theta0=single(theta0) if variant == VARIANTS[2] else theta0,  # ty: ignore[invalid-argument-type]
            weight='weight' if weighted else None,
        )
    return sorted(tuple(sorted(members)) for members in cover.values())


def binary(  # noqa: PLR0913
    build: Path,
    graph: nx.DiGraph,
    rho0: float,
    theta0: float,
    *,
    weighted: bool,
    sequence: int | None,
) -> list[tuple[Any, ...]]:
    """Run the authors' binary on `graph`, as shipped or (with a sequence) on shared merge draws in canonical form."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'network.txt'
        with path.open('w') as handle:
            for u, v, data in graph.edges(data=True):
                handle.write(f'{u} {v} {data["weight"]:.6g}\n' if weighted else f'{u} {v}\n')
        args = [
            str(build / ('cd-dawn' if sequence is None else 'cd-dawn-seq')),
            str(path),
            *(['-w'] if weighted else []),
            '-rh',
            f'{rho0:.2f}',
            '-ov',
            f'{theta0:.2f}',
        ]
        env = {**os.environ, **({} if sequence is None else {'CDDAWN_SEQ_SEED': str(sequence)})}
        subprocess.run(args, cwd=tmp, env=env, check=True, capture_output=True)
        lines = (Path(tmp) / 'cd-dawn-coms.txt').read_text().splitlines()
    return sorted(tuple(sorted(int(x) for x in line.split())) for line in lines if line.strip())


def _small_graphs() -> list[tuple[str, nx.DiGraph, bool]]:
    # Kumar et al.'s Figure 2
    from test_cd_dawn import FIG2_EDGES  # noqa: PLC0415  # ty: ignore[import-not-found]

    figure = nx.DiGraph()
    figure.add_weighted_edges_from(FIG2_EDGES)
    rng = random.Random(7)
    blocks = nx.DiGraph()
    for block in range(6):
        nodes = range(1 + block * 30, 1 + (block + 1) * 30)
        blocks.add_weighted_edges_from(
            (u, v, rng.choice([1, 2, 3]))
            for u in nodes
            for v in nodes
            if u != v and rng.random() < 0.3  # noqa: PLR2004
        )
    for _ in range(60):
        u, v = rng.randrange(1, 181), rng.randrange(1, 181)
        if u != v:
            blocks.add_edge(u, v, weight=1)
    return [
        ('Figure 2, weighted', figure, True),
        ('Figure 2, unweighted', figure, False),
        ('planted blocks, weighted', blocks, True),
        ('planted blocks, unweighted', blocks, False),
    ]


def _identity(build: Path, name: str, graph: nx.DiGraph, *, weighted: bool) -> list[dict[str, Any]]:
    """Compare the covers at every setting, sequence, and variant. `setting` indexes :data:`IDENTITY_SETTINGS`."""
    rows = []
    for setting, (rho0, theta0) in enumerate(IDENTITY_SETTINGS):
        for sequence in IDENTITY_SEQUENCES:
            theirs = binary(build, graph, rho0, theta0, weighted=weighted, sequence=sequence)
            for variant in VARIANTS:
                ours = reimplemented(graph, rho0, theta0, weighted=weighted, variant=variant, sequence=sequence)
                rows.append(
                    {
                        'graph': name,
                        'setting': setting,
                        'sequence': sequence,
                        'variant': variant,
                        'identical': ours == theirs,
                        'communities': len(ours),
                        'program_communities': len(theirs),
                    },
                )
    return rows


def _lfr(task: tuple[str, str]) -> dict[str, Any]:
    """One suite graph: the cover comparison, and the binary's scores over the pooled grid."""
    build, stem = Path(task[0]), task[1]
    benchmark = load_lfr(SUITE / f'{stem}.json.gz')
    # the binary reads integer node ids shifted by one so they are never zero
    graph = nx.relabel_nodes(benchmark.graph, {node: node + 1 for node in benchmark.graph})
    truth = {label: [node + 1 for node in members] for label, members in benchmark.ground_truth.items()}
    nodes = sorted(graph.nodes())
    scores = []
    # a setting is stored as its index into the grid
    for setting, (rho0, theta0) in enumerate(GRID):
        runs = {
            sequence: _score_against_reference(
                dict(enumerate(map(list, binary(build, graph, rho0, theta0, weighted=False, sequence=sequence)))),
                truth,
                nodes,
            )
            for sequence in (None, *SCORE_SEQUENCES)
        }
        scores.append(
            {
                'setting': setting,
                **{f'gt_{index}': fmean(runs[s][index] for s in SCORE_SEQUENCES) for index in ('omega', 'f1', 'onmi')},
                'gt_omega_as_shipped': runs[None]['omega'],
            },
        )
    planted = sum(len(members) for members in truth.values()) > len(nodes)
    return {
        'stem': stem,
        'mu': float(benchmark.params['mu']),
        'planted_overlap': planted,
        'identity': _identity(build, stem, graph, weighted=False),
        'scores': scores,
    }


def main() -> int:
    """Run both comparisons and write one record per suite graph."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--binary-dir',
        type=Path,
        required=True,
        help='the directory holding `cd-dawn` and `cd-dawn-seq` (see the module docstring)',
    )
    parser.add_argument(
        '--source',
        type=Path,
        default=None,
        help='the `cd-dawn.cpp` they were built from, to record its hash',
    )
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'cd_dawn_program.json')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--graphs', type=int, default=None, help='only the first N suite graphs (a smoke test)')
    args = parser.parse_args()
    build = args.binary_dir.resolve()
    for name in ('cd-dawn', 'cd-dawn-seq'):
        if not (build / name).exists():
            parser.error(f'{build / name} not found. Build it following the module docstring')
    stems = sorted(path.name.removesuffix('.json.gz') for path in SUITE.glob('lfr_mu*_on*_om2.json.gz'))[: args.graphs]
    small = [
        row for name, graph, weighted in _small_graphs() for row in _identity(build, name, graph, weighted=weighted)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        graphs = []
        for record in pool.map(_lfr, [(str(build), stem) for stem in stems]):
            graphs.append(record)
            print(
                f'{record["stem"]}: {sum(r["identical"] for r in record["identity"])} of {len(record["identity"])}',
                flush=True,
            )
    payload = {
        'program': 'cd-dawn.cpp (github.com/abhinavkumariitd/cd-dawn), compiled unmodified',
        'source_sha256': hashlib.sha256(args.source.read_bytes()).hexdigest() if args.source else None,
        'machine': platform.machine(),
        'identity_settings': IDENTITY_SETTINGS,
        'identity_sequences': IDENTITY_SEQUENCES,
        'grid': GRID,
        'score_sequences': SCORE_SEQUENCES,
        'variants': VARIANTS,
        'small_graphs': small,
        'graphs': graphs,
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'{len(graphs)} suite graphs and {len(small)} small-graph comparisons -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
