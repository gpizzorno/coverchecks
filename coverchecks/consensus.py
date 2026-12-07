"""Module for consensus clustering, after Lancichinetti and Fortunato (2012)."""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import networkx as nx

Detector = Callable[[nx.Graph | nx.DiGraph, int], dict[Any, list[Any]]]

DEFAULT_RUNS = 10
DEFAULT_TAU = 0.5
DEFAULT_MAX_ITERATIONS = 10

# graph attribute marking a graph as a consensus matrix
# a base method reads the weights of a graph marked as such
# and ignores the original weights
CONSENSUS_GRAPH = 'is_consensus_matrix'


def coassociation(covers: list[dict[Any, list[Any]]]) -> dict[tuple[Any, Any], float]:
    """Return D, the fraction of covers placing each co-occurring pair together.

    A pair counts once per cover in which the two share any community, so D stays a
    frequency in [0, 1].
    """
    counts: dict[tuple[Any, Any], int] = defaultdict(int)
    for cover in covers:
        seen: set[tuple[Any, Any]] = set()
        for members in cover.values():
            ordered = sorted(members, key=str)
            for index, first in enumerate(ordered):
                for second in ordered[index + 1 :]:
                    pair = (first, second)
                    if pair not in seen:
                        seen.add(pair)
                        counts[pair] += 1
    total = len(covers)
    return {pair: count / total for pair, count in counts.items()}


def consensus_graph(
    matrix: dict[tuple[Any, Any], float],
    nodes: list[Any],
    tau: float,
) -> nx.Graph:
    """Build the thresholded consensus graph, reconnecting any vertex orphaned by the threshold.

    Arguments:
        matrix: Output of :func:`coassociation`.
        nodes: Every node that must appear, including any never placed by the covers.
        tau: Entries below this are dropped.

    Returns:
        An undirected, weighted graph on `nodes`, carrying :data:`CONSENSUS_GRAPH` in its graph
        attributes.

    """
    graph = nx.Graph()
    graph.graph[CONSENSUS_GRAPH] = True
    graph.add_nodes_from(nodes)
    for (first, second), weight in matrix.items():
        if weight >= tau:
            graph.add_edge(first, second, weight=weight)

    # a vertex orphaned by the threshold is joined to its highest-weight partner
    best: dict[Any, tuple[float, Any]] = {}
    for (first, second), weight in matrix.items():
        if weight > best.get(first, (0.0, None))[0]:
            best[first] = (weight, second)
        if weight > best.get(second, (0.0, None))[0]:
            best[second] = (weight, first)
    for node in nodes:
        if graph.degree(node) == 0 and node in best:
            weight, partner = best[node]
            graph.add_edge(node, partner, weight=weight)
    return graph


def block_diagonality(matrix: dict[tuple[Any, Any], float]) -> float:
    """Return the share of co-associations that are near-unanimous (at least 0.9).

    It approaches 1 as the runs approach agreement, when D is block-diagonal.
    """
    if not matrix:
        return 0.0
    return sum(1 for value in matrix.values() if value >= 0.9) / len(matrix)  # noqa: PLR2004


def _canonical(cover: dict[Any, list[Any]]) -> frozenset[frozenset]:
    """Return a cover's identity, independent of community ids and member order."""
    return frozenset(frozenset(members) for members in cover.values())


def consensus_cover(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    detector: Detector,
    *,
    n_runs: int = DEFAULT_RUNS,
    tau: float = DEFAULT_TAU,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    seed_base: int = 42,
    initial_covers: list[dict[Any, list[Any]]] | None = None,
    map_fn: Callable[..., Iterable] = map,
    retain_dir: str | Path | None = None,
) -> tuple[dict[Any, list[Any]], dict[str, Any]]:
    """Run the Lancichinetti-Fortunato procedure and return a reproducible cover.

    The method runs `n_runs` times, then `n_runs` times on their co-association matrix thresholded
    at `tau`, repeating until every run agrees (Lancichinetti and Fortunato 2012). Without agreement,
    the cover returned is the final ensemble's :func:`most_representative`.

    Arguments:
        graph: The graph to cluster.
        detector: `(graph, seed) -> cover`, which must handle an undirected, weighted graph.
        n_runs: Runs per iteration.
        tau: Consensus threshold. Entries below it are zeroed.
        max_iterations: Give up after this many rounds without unanimity.
        seed_base: Run `j` of iteration `i` uses seed `seed_base + 100 * i + j`, so that rounds
            repeat no seed while `n_runs` is at most 100. Streams seeded 1,000 apart share first-round
            seeds on the same graph once `n_runs` exceeds 1,000.
        initial_covers: Covers for iteration 1, if already computed. Must come from `n_runs`
            runs on `graph` itself.
        map_fn: Runs each iteration's `n_runs` method calls, parallelized by a process pool's `map`
            if the method and graph are picklable.
        retain_dir: A directory to write every examined ensemble into, as
            `iter<k>_run<j>.json.gz`, with `report.json` holding the report and the fallback rule
            applied, or None to keep nothing.

    Returns:
        `(cover, report)`, the report recording whether the procedure converged, its iterations,
        and the per-iteration agreement.

    """
    nodes = list(graph.nodes())
    covers = (
        initial_covers
        if initial_covers is not None
        else list(
            map_fn(detector, [graph] * n_runs, [seed_base + run for run in range(n_runs)]),
        )
    )

    report: dict[str, Any] = {
        'n_runs': n_runs,
        'tau': tau,
        'converged': False,
        'iterations': 0,
        'distinct_covers_per_iteration': [],
        # the continuous counterpart of exact agreement
        'block_diagonality_per_iteration': [],
    }

    retain = Path(retain_dir) if retain_dir is not None else None
    if retain is not None:
        retain.mkdir(parents=True, exist_ok=True)

    def _retain_ensemble(examined: int, ensemble: list[dict[Any, list[Any]]]) -> None:
        """Write the ensemble examined at step `examined`, one gz-JSON file per run."""
        if retain is None:
            return
        for run, cover in enumerate(ensemble):
            # the seed that reproduces the run, or None for the caller's `initial_covers`
            if examined == 1:
                seed = None if initial_covers is not None else seed_base + run
            else:
                seed = seed_base + 100 * (examined - 1) + run
            path = retain / f'iter{examined}_run{run:03d}.json.gz'
            with gzip.open(path, 'wt', encoding='utf-8') as handle:
                json.dump(
                    {
                        'iteration': examined,
                        'run': run,
                        'seed': seed,
                        'cover': {str(cid): list(members) for cid, members in cover.items()},
                    },
                    handle,
                )

    def _write_report(fallback: str | None) -> None:
        if retain is not None:
            (retain / 'report.json').write_text(json.dumps({**report, 'fallback': fallback}, indent=1))

    for iteration in range(1, max_iterations + 1):
        report['iterations'] = iteration
        distinct = len({_canonical(cover) for cover in covers})
        report['distinct_covers_per_iteration'].append(distinct)
        _retain_ensemble(iteration, covers)
        if distinct == 1:
            report['converged'] = True
            _write_report(None)
            return {cid: list(members) for cid, members in covers[0].items()}, report

        matrix = coassociation(covers)
        report['block_diagonality_per_iteration'].append(
            round(block_diagonality(matrix), 4),
        )
        working = consensus_graph(matrix, nodes, tau)
        covers = list(
            map_fn(
                detector,
                [working] * n_runs,
                [seed_base + 100 * iteration + run for run in range(n_runs)],
            )
        )

    report['distinct_covers_per_iteration'].append(
        len({_canonical(cover) for cover in covers}),
    )
    report['block_diagonality_per_iteration'].append(
        round(block_diagonality(coassociation(covers)), 4),
    )
    # not converged, so the run that agrees most with the others is returned
    _retain_ensemble(max_iterations + 1, covers)
    _write_report('most_representative')
    return most_representative(covers), report


def most_representative(covers: list[dict[Any, list[Any]]]) -> dict[Any, list[Any]]:
    """Return the cover sharing the most pairs with the rest of the ensemble.

    The score, the co-association mass over the pairs co-clustered by a cover, never falls when
    communities merge, so the rule favours the coarser, less overlapping covers.
    """
    matrix = coassociation(covers)
    best_score, best = -1.0, covers[0]
    for cover in covers:
        pairs = coassociation([cover])
        score = sum(matrix.get(pair, 0.0) for pair in pairs)
        if score > best_score:
            best_score, best = score, cover
    return {cid: list(members) for cid, members in best.items()}


def fallback_cover(
    covers: list[dict[Any, list[Any]]],
    rule: str = 'representative',
    seed: int | None = None,
) -> dict[Any, list[Any]]:
    """Return the cover reported by a non-converged stream under `rule`.

    `'representative'` takes :func:`most_representative`, `'first'` takes run 0, and `'random'`
    draws uniformly with `seed`.
    """
    if rule == 'representative':
        return most_representative(covers)
    if rule == 'first':
        return {cid: list(members) for cid, members in covers[0].items()}
    if rule == 'random':
        chosen = random.Random(seed).choice(covers)
        return {cid: list(members) for cid, members in chosen.items()}
    msg = f"rule must be 'representative', 'first', or 'random', got {rule!r}"
    raise ValueError(msg)
