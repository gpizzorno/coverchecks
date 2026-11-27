"""Infomap (Rosvall and Bergstrom 2008)."""

from __future__ import annotations

from typing import Any

import networkx as nx

# Infomap's documented defaults
# Markov time 1 and one trial
DEFAULT_MARKOV_TIME = 1.0
DEFAULT_TRIALS = 1
# teleportation probability of the directed flow model
TELEPORTATION = 0.15


def infomap_options(  # noqa: PLR0913
    *,
    directed: bool,
    markov_time: float,
    num_trials: int,
    seed: int,
    to_nodes: bool = False,
    recorded_teleportation: bool = False,
) -> str:
    """Return the command-line options equivalent to :func:`infomap_partition`'s, for the package's own binary."""
    flags = ' '.join(
        flag
        for flag, on in (
            ('--directed', directed),
            ('--to-nodes', to_nodes),
            ('--recorded-teleportation', recorded_teleportation),
        )
        if on
    )
    return (
        f'--two-level {flags} --markov-time {markov_time} --num-trials {num_trials} --seed {seed} '
        f'--teleportation-probability {TELEPORTATION} --silent'
    ).replace('  ', ' ')


def infomap_partition(  # noqa: PLR0913
    graph: nx.Graph | nx.DiGraph,
    *,
    markov_time: float = DEFAULT_MARKOV_TIME,
    num_trials: int = DEFAULT_TRIALS,
    seed: int,
    weight: str | None = None,
    to_nodes: bool = False,
    recorded_teleportation: bool = False,
) -> dict[int, list[Any]]:
    """Partition `graph` with Infomap, two-level, on the flow model that matches the graph's direction.

    Arguments:
        graph: The graph. A DiGraph is read with its directions (the directed flow model), an undirected graph without.
        markov_time: Infomap's resolution parameter (`--markov-time`).
        num_trials: Optimizations to run, the one of shortest description length kept (`--num-trials`).
        seed: Infomap's random seed (`--seed`), a positive integer.
        weight: Edge attribute to read as the link weight, or None for unit weights.
        to_nodes: Teleport to a node chosen uniformly (`--to-nodes`), not to a link as the package does by default.
        recorded_teleportation: Count the teleportation steps in the description length
            (`--recorded-teleportation`). With `to_nodes`, this is Rosvall and Bergstrom's walk.

    Returns:
        Module -> members, every node of `graph` in exactly one module.

    Raises:
        ValueError: if `seed` is not positive, or `markov_time` or `num_trials` is not.
        ImportError: if the `infomap` package is not installed.

    """
    if seed < 1 or markov_time <= 0 or num_trials < 1:
        msg = f'Infomap needs a positive seed, Markov time and trial count; got {seed}, {markov_time}, {num_trials}'
        raise ValueError(msg)
    try:
        from infomap import Infomap  # noqa: PLC0415
    except ImportError as error:
        msg = 'the infomap package is not installed; run: pip install "infomap==2.15.1" (pinned in pyproject.toml)'
        raise ImportError(msg) from error
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    # passed only when set, since 2.15.1 warns that the two leave this signature in 3.0
    walk: dict[str, Any] = {
        name: True for name, on in (('to_nodes', to_nodes), ('recorded_teleportation', recorded_teleportation)) if on
    }
    engine = Infomap(
        two_level=True,
        directed=graph.is_directed(),
        markov_time=float(markov_time),
        num_trials=int(num_trials),
        seed=int(seed),
        teleportation_probability=TELEPORTATION,
        silent=True,
        **walk,
    )
    engine.add_nodes(range(len(nodes)))
    for source, target, data in graph.edges(data=True):
        engine.add_link(index[source], index[target], float(data.get(weight, 1.0)) if weight else 1.0)
    # the modules come from `run()`'s result, since `Infomap.get_modules` is deprecated
    result = engine.run()
    modules: dict[int, list[Any]] = {}
    for node_id, module in result.modules().items():
        modules.setdefault(int(module), []).append(nodes[node_id])
    placed = sum(len(members) for members in modules.values())
    if placed != len(nodes):
        msg = f'Infomap placed {placed} of {len(nodes)} nodes'
        raise RuntimeError(msg)
    return dict(enumerate(modules[module] for module in sorted(modules)))
