"""Weighted Edge Clustering Adjusting for Noise--WECAN--Li & Sewell (2025)."""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.tools import tools_dir

_R_SCRIPT = Path(__file__).parent / 'wecan_run.R'
# the R library built by `scripts/build_wecan_rlib.sh`
# used when neither `r_libs` nor `$R_LIBS_USER` points to another one
DEFAULT_RLIB = tools_dir() / 'rlib'

# WECAN fails if the edge weights have too little variance, so a minimum spread is enforced
_MIN_WEIGHT_SPREAD = 0.01

# guards log(0) for zero or negative weights
_LOG_FLOOR = 1e-6

# the noise cluster's label, a fixed position in the model that cannot be inferred from the labels
# `Z_est` is the 1-based row-wise argmax column of `Pmk_all`, and column 1 is the noise component
_NOISE_LABEL = 1


class WecanDegenerateWeightsError(ValueError):
    """Raised when the edge weights carry too little variance for WECAN to model."""

    def __init__(self, spread: float) -> None:
        """Explain that WECAN is a weighted method and cannot take an unweighted graph."""
        super().__init__(
            f'edge weights have standard deviation {spread:.2e}, too small for WECAN to fit. '
            f'It is a *weighted* edge-clustering model: an unweighted graph (every weight 1.0) '
            f'gives it nothing to model and fails inside igraph with an unrelated message. '
            f'Use a weighted graph, e.g. generate_lfr(weighted=True).',
        )


class WecanNotInstalledError(RuntimeError):
    """Raised when Rscript or the WECAN R package is unavailable."""

    def __init__(self, detail: str) -> None:
        """Build the error with a pointer to the install recipe."""
        super().__init__(
            f'{detail}\nRun `bash scripts/build_wecan_rlib.sh` to build the R library at {DEFAULT_RLIB}, '
            f'or set R_LIBS_USER to one that already has WECAN and aLSEC. '
            f'docs/wecan_setup.md records the installation steps.',
        )


def wecan(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    weight: str | None = None,
    max_clusters: int = 20,
    latent_dim: int = 3,
    noise_mean: float = 0.1,
    distribution: str = 'Normal',
    log_weights: bool = True,  # noqa: FBT001
    max_iter: int = 1000,
    max_iter_vb: int = 100,
    min_community_size: int = 1,
    drop_noise: bool = True,  # noqa: FBT001
    seed: int = 42,
    r_libs: str | None = None,
    timeout: int = 7200,
) -> dict[int, list[Any]]:
    """Cluster edges with WECAN and return community ID -> member nodes.

    A node joins the community of every edge it has.

    Arguments:
        graph: NetworkX graph. An undirected one is sent as both arcs of every edge.
        weight: Edge attribute to use as weight. None gives every edge weight 1.0 and so raises
            :class:`WecanDegenerateWeightsError`.
        max_clusters: `K`, an upper bound on the number of clusters, pruned by the sparse finite mixture.
        latent_dim: `p`, the dimension of the latent sending and receiving space.
        noise_mean: Prior mean for the noise component.
        distribution: Weight family. Only 'Normal' works, since 'Poisson' fails inside the package.
        log_weights: Fit the Normal to `log(weight)`, the paper's log-normal model of the non-noisy edges. With
            raw weights the fit fails on larger graphs.
        max_iter: EM iterations, 1,000 by the package's default. Too few under-select clusters.
        max_iter_vb: Variational Bayes iterations per EM step.
        min_community_size: Drop communities below this.
        drop_noise: Discard the noise cluster, the edges fitted by the model to no structure, rather than return it as
            a community.
        seed: Passed to R's RNG.
        r_libs: Extra R library path. Defaults to `$R_LIBS_USER`, then :data:`DEFAULT_RLIB`.
        timeout: Seconds before the R process is killed.

    Returns:
        Community ID -> list of node IDs, nodes free to appear in several. A node with only noise edges
        appears in none.

    """
    directed = graph if graph.is_directed() else graph.to_directed()
    nodes = list(directed.nodes())
    index = {node: i + 1 for i, node in enumerate(nodes)}  # R is 1-based

    edges = [(u, v) for u, v in directed.edges() if u != v]
    if not edges:
        return {}

    weights = [float(directed[u][v].get(weight, 1.0)) if weight is not None else 1.0 for u, v in edges]
    spread = statistics.pstdev(weights) if len(weights) > 1 else 0.0
    if spread < _MIN_WEIGHT_SPREAD:
        raise WecanDegenerateWeightsError(spread)

    if log_weights:
        weights = [math.log(max(w, _LOG_FLOOR)) for w in weights]

    work = Path(tempfile.mkdtemp(prefix='wecan-'))
    try:
        edge_file = work / 'edges.tsv'
        with edge_file.open('w') as handle:
            for (u, v), w in zip(edges, weights, strict=True):
                handle.write(f'{index[u]}\t{index[v]}\t{w}\n')

        out_file = work / 'clusters.json'
        env = dict(os.environ)
        libs = r_libs or env.get('R_LIBS_USER', '') or (str(DEFAULT_RLIB) if DEFAULT_RLIB.is_dir() else '')
        if libs:
            env['R_LIBS_USER'] = libs

        command = [
            'Rscript',
            str(_R_SCRIPT),
            str(edge_file),
            str(out_file),
            str(max_clusters),
            str(latent_dim),
            str(noise_mean),
            distribution,
            str(max_iter),
            str(max_iter_vb),
            str(seed),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False, env=env)
        except FileNotFoundError as exc:
            msg = 'Rscript not found on PATH.'
            raise WecanNotInstalledError(msg) from exc

        if not out_file.exists():
            tail = (result.stderr or result.stdout).strip()[-400:]
            msg = f'WECAN produced no output (exit {result.returncode}): {tail}'
            raise WecanNotInstalledError(msg)

        assignments = json.loads(out_file.read_text())
        return _edges_to_communities(
            edges,
            assignments['clusters'],
            drop_noise=drop_noise,
            min_community_size=min_community_size,
        )
    finally:
        import shutil  # noqa: PLC0415

        shutil.rmtree(work, ignore_errors=True)


def _edges_to_communities(
    edges: list[tuple[Any, Any]],
    clusters: list[int],
    *,
    drop_noise: bool,
    min_community_size: int,
) -> dict[int, list[Any]]:
    """Map an edge clustering to a node cover: a node joins each of its edges' communities."""
    if len(clusters) != len(edges):
        msg = f'WECAN returned {len(clusters)} assignments for {len(edges)} edges'
        raise RuntimeError(msg)

    members: dict[int, set[Any]] = {}
    for (source, target), label in zip(edges, clusters, strict=True):
        if drop_noise and label == _NOISE_LABEL:
            continue
        members.setdefault(label, set()).update((source, target))

    return {
        i: sorted(nodes, key=repr)
        for i, nodes in enumerate(
            members[label] for label in sorted(members) if len(members[label]) >= min_community_size
        )
    }
