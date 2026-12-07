"""Module to validate a quality measure, any callable `measure(graph, cover)` that returns one score, against a planted cover."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import networkx as nx

# a quality measure
Measure = Callable[[Any, dict[Any, list[Any]]], float]

NOISE_LEVELS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)

# slack allowed between two noise levels before a higher mean counts as a rise
NOISE_TOLERANCE = 1e-12

# draws of each noise level
NOISE_DRAWS = 30

# the number of standard errors beyond which a rise is considered significant
NOISE_RESOLUTION = 2.0

# rungs of the split ladder
# a `best_rival_at` on the last rung means a
# measure's split maximum may lie deeper than this
SPLIT_STEPS = 8


def merge_ladder(
    truth: Mapping[Any, Sequence[Any]],
    steps: int,
    *,
    rule: str = 'smallest',
    seed: int = 0,
) -> list[dict[int, list[Any]]]:
    """Fuse two communities `steps` times, returning the cover after each fusion.

    `rule` selects the pair to fuse:

    * ``'smallest'``: the two smallest, the ladder of the criteria paper.
    * ``'random'``: a uniformly random pair, as a control.
    """
    if rule not in ('smallest', 'random'):
        msg = f"rule must be 'smallest' or 'random', got {rule!r}"
        raise ValueError(msg)
    rng = random.Random(seed)
    ladder = []
    current = {cid: list(members) for cid, members in truth.items()}
    for _ in range(steps):
        if len(current) < 2:  # noqa: PLR2004
            break
        if rule == 'random':
            a, b = rng.sample(sorted(current), 2)
        else:
            order = sorted(current, key=lambda c: len(current[c]))
            a, b = order[0], order[1]
        # members come from `current`, not `truth`, since the keys are re-indexed at each step
        fused = sorted(set(current[a]) | set(current[b]))
        remaining = [list(m) for cid, m in current.items() if cid not in (a, b)]
        current = dict(enumerate([*remaining, fused]))
        ladder.append({i: list(m) for i, m in current.items()})
    return ladder


def split_ladder(
    truth: Mapping[Any, Sequence[Any]],
    steps: int,
    seed: int,
    *,
    rule: str = 'random',
    graph: nx.Graph | nx.DiGraph | None = None,
) -> list[dict[int, list[Any]]]:
    """Halve the largest community `steps` times, returning the cover after each split.

    `rule` selects how the largest community is halved:

    * ``'random'``: a uniformly random half.
    * ``'structural'``: along its sparsest internal cut (:func:`_structural_bisection`), which
      needs `graph`.
    """
    if rule not in ('random', 'structural'):
        msg = f"rule must be 'random' or 'structural', got {rule!r}"
        raise ValueError(msg)
    if rule == 'structural' and graph is None:
        msg = 'the structural split needs the graph'
        raise ValueError(msg)
    rng = random.Random(seed)
    ladder = []
    current = dict(enumerate(list(m) for m in truth.values()))
    for _ in range(steps):
        biggest = max(current, key=lambda c: len(current[c]))
        members = list(current[biggest])
        if len(members) < 2:  # noqa: PLR2004
            break
        if rule == 'random':
            rng.shuffle(members)
            half = len(members) // 2
            first, second = members[:half], members[half:]
        else:
            assert graph is not None
            first, second = _structural_bisection(graph, members, seed)
        current.pop(biggest)
        current = dict(enumerate(current.values()))
        current[len(current)] = sorted(first)
        current[len(current)] = sorted(second)
        ladder.append({i: list(m) for i, m in current.items()})
    return ladder


def _structural_bisection(graph: nx.Graph | nx.DiGraph, members: list[Any], seed: int) -> tuple[list, list]:
    """Bisect one community along its sparsest internal cut.

    The induced subgraph is taken undirected. A disconnected community splits into its largest
    component and the rest. A connected one splits by the sign of its Fiedler vector, refined by
    Kernighan-Lin, and both steps are seeded.
    """
    sub = graph.subgraph(members).to_undirected()
    sub.add_nodes_from(members)
    components: list[set[Any]] = sorted(nx.connected_components(sub), key=len, reverse=True)
    if len(components) > 1:
        first = set(components[0])
        return sorted(first, key=repr), sorted(set(members) - first, key=repr)
    fiedler = nx.fiedler_vector(sub, method='tracemin_lu', seed=seed)
    order = list(sub.nodes())
    first = {node for node, value in zip(order, fiedler, strict=True) if value < 0}
    if not first or len(first) == len(order):
        first = set(order[: len(order) // 2])
    first, second = nx.algorithms.community.kernighan_lin_bisection(
        sub, partition=(first, set(order) - first), seed=seed
    )
    return sorted(first, key=repr), sorted(second, key=repr)


def noise_ladder(
    truth: Mapping[Any, Sequence[Any]],
    nodes: list[Any],
    level: float,
    seed: int,
) -> dict[int, list[Any]]:
    """Reassign each membership with probability `level` to a community of `truth` drawn uniformly.

    The draw is per membership, not per node, so the fraction reassigned
    is `level` in expectation only. A community left empty is dropped.
    """
    rng = random.Random(seed)
    cids = list(truth)
    noisy: dict[int, list[Any]] = {cid: [] for cid in cids}
    memberships = {node: [c for c in cids if node in set(truth[c])] for node in nodes}
    for node in nodes:
        for cid in memberships[node]:
            target = rng.choice(cids) if rng.random() < level else cid
            noisy[target].append(node)
    return {cid: sorted(set(members)) for cid, members in noisy.items() if members}


def is_partition(cover: Mapping[Any, Sequence[Any]]) -> bool:
    """Report whether the cover is a partition."""
    return sum(len(members) for members in cover.values()) == len(node_set(cover))


def node_set(cover: Mapping[Any, Sequence[Any]]) -> set[Any]:
    """Return every node placed by the cover."""
    return {node for members in cover.values() for node in members}


def assert_conserved(
    stem: str,
    name: str,
    rungs: Sequence[Mapping[Any, Sequence[Any]]],
    truth: Mapping[Any, Sequence[Any]],
) -> None:
    """Refuse a ladder that has destroyed the structure it was meant to reshape.

    Every rung must keep the node set of `truth`. The membership count must also be kept where the
    communities of `truth` are disjoint.

    Raises:
        ValueError: if any rung drops a node, or changes the membership count of a disjoint `truth`.

    """
    truth_nodes = node_set(truth)
    truth_memberships = sum(len(members) for members in truth.values())
    partition = truth_memberships == len(truth_nodes)

    for index, cover in enumerate(rungs):
        missing = truth_nodes - node_set(cover)
        if missing:
            msg = (
                f'{stem}: the {name} ladder dropped {len(missing)} node(s) at rung {index} '
                f'(k={len(cover)}). A ladder reshapes a cover. It never shrinks its node set.'
            )
            raise ValueError(msg)
        if partition:
            memberships = sum(len(members) for members in cover.values())
            if memberships != truth_memberships:
                msg = (
                    f'{stem}: the {name} ladder changed the membership count of a partition '
                    f'at rung {index} (k={len(cover)}): {truth_memberships} -> {memberships}.'
                )
                raise ValueError(msg)


@dataclass(frozen=True)
class LadderVerdict:
    """Score and verdict for a single ladder.

    A tie with a rival counts as peaking at the reference. The granularity ladders pass by peaking at the
    reference, and the noise ladder passes only if no level's mean score rises above the one before it,
    starting from the reference, by more than :data:`NOISE_RESOLUTION` standard errors. On the noise ladder
    `best_rival` is the highest level mean.
    """

    # 'merge', 'split', 'split_structural', or 'noise'
    ladder: str
    # the measure at the reference cover
    reference: float
    # the highest score reached by any rung of this ladder
    best_rival: float
    # the position of that rival, 'k=<count>' on the granularity ladders and 'p=<level>' on noise
    best_rival_at: str
    peaks_at_reference: bool
    # whether the ladder is passed
    passes: bool
    # on the noise ladder, the first level with a mean rising resolvably above the one before it, else None
    first_rise_at: str | None = None


@dataclass(frozen=True)
class ProtocolVerdict:
    """The result of the evaluation protocol."""

    # the measure at the reference cover
    reference: float
    ladders: tuple[LadderVerdict, ...]
    # the measure at the whole graph as one community
    one_community: float
    # the measure at the cover of singletons
    singletons: float

    @property
    def beats_degenerate(self) -> bool:
        """Whether the reference cover strictly outscores both degenerate covers."""
        return self.reference > self.one_community and self.reference > self.singletons

    @property
    def passes(self) -> bool:
        """Whether every ladder is passed and the reference beats both degenerate covers."""
        return self.beats_degenerate and all(ladder.passes for ladder in self.ladders)

    def failures(self) -> tuple[str, ...]:
        """List the ladders not passed, and 'degenerate' if the reference does not beat both degenerate covers.

        In the criteria paper's reading, 'merge' marks a preference for coarse covers, 'split' and
        'split_structural' a preference for fine ones, and 'noise' insensitivity to structure.
        """
        failed = [ladder.ladder for ladder in self.ladders if not ladder.passes]
        if not self.beats_degenerate:
            failed.append('degenerate')
        return tuple(failed)


def _read(name: str, reference: float, rungs: Iterable[tuple[str, float]]) -> LadderVerdict:
    at, best = max(rungs, key=lambda rung: rung[1])
    return LadderVerdict(
        ladder=name,
        reference=reference,
        best_rival=best,
        best_rival_at=at,
        peaks_at_reference=reference >= best,
        passes=reference >= best,
    )


def noise_draws(
    truth: Mapping[Any, Sequence[Any]],
    nodes: list[Any],
    levels: Iterable[float],
    *,
    draws: int = NOISE_DRAWS,
    seed: int = 42,
) -> Iterator[tuple[float, int, dict[int, list[Any]]]]:
    """Yield `(level, draw, cover)` for every level above zero, in rising order, and every draw of it.

    Draw `i` of every level is seeded `seed + i`.
    """
    if draws < 1:
        msg = 'draws must be at least one'
        raise ValueError(msg)
    for level in sorted(levels):
        if level > 0:
            for draw in range(draws):
                yield level, draw, noise_ladder(truth, nodes, level, seed=seed + draw)


def mean_and_error(scores: Sequence[float]) -> tuple[float, float]:
    """Return the mean of one level's draws and its standard error (zero for a single draw)."""
    error = statistics.stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else 0.0
    return statistics.fmean(scores), error


def first_resolved_rise(
    reference: float,
    profile: Iterable[tuple[str, float, float]],
    *,
    resolution: float = NOISE_RESOLUTION,
) -> str | None:
    """Name the first level with a mean exceeding the level before it by more than `resolution` standard errors.

    `profile` holds `(label, mean, standard error)` per level in rising order, and the reference before the
    first level has no error. A rise must also exceed :data:`NOISE_TOLERANCE`, which decides it when every
    error is zero. Returns None when no level rises.

    """
    previous_mean, previous_error = reference, 0.0
    for label, mean, error in profile:
        if mean - previous_mean > max(resolution * math.hypot(error, previous_error), NOISE_TOLERANCE):
            return label
        previous_mean, previous_error = mean, error
    return None


def _read_noise(reference: float, profile: Iterable[tuple[str, float, float]]) -> LadderVerdict:
    """Read the noise ladder from its level means, passed only if no mean rises resolvably above the one before."""
    profile = list(profile)
    at, best, _ = max(profile, key=lambda level: level[1])
    first_rise = first_resolved_rise(reference, profile)
    return LadderVerdict(
        ladder='noise',
        reference=reference,
        best_rival=best,
        best_rival_at=at,
        peaks_at_reference=reference >= best,
        passes=first_rise is None,
        first_rise_at=first_rise,
    )


def validate_measure(  # noqa: PLR0913
    measure: Measure,
    graph: nx.Graph | nx.DiGraph,
    cover: dict[Any, list[Any]],
    *,
    split_steps: int = SPLIT_STEPS,
    noise_levels: Iterable[float] = NOISE_LEVELS,
    noise_draws_per_level: int = NOISE_DRAWS,
    seed: int = 42,
) -> ProtocolVerdict:
    """Test a measure against the validation protocol.

    `measure` scores a cover on a graph (:data:`Measure`), and `cover` is the trusted reference, community id
    to members. The merge ladder runs to a single community, the split ladder runs `split_steps` rungs under
    both rules, and the noise ladder draws `noise_draws_per_level` covers at each level of `noise_levels` above
    zero. The paper's invariants are asserted at every rung, and the merge ladder's floor must score like the
    one-community cover.

    Raises:
        ValueError: on a malformed reference (fewer than two communities, an empty community, or a
            node absent from the graph), a `split_steps` below 1, no noise level above zero, a
            broken ladder, or a measure with disagreeing floor-rung and one-community scores.

    """
    if len(cover) < 2:  # noqa: PLR2004
        msg = 'the reference cover must hold at least two communities. The protocol compares it against coarser ones'
        raise ValueError(msg)
    if any(not members for members in cover.values()):
        msg = 'the reference cover holds an empty community'
        raise ValueError(msg)
    stray = node_set(cover) - set(graph)
    if stray:
        msg = f'the graph does not contain {len(stray)} node(s) placed by the reference cover'
        raise ValueError(msg)

    if split_steps < 1:
        msg = 'split_steps must be at least one. The split ladder needs a rung to stand on'
        raise ValueError(msg)
    nodes = sorted(graph, key=repr)
    merge = merge_ladder(cover, len(cover) - 1)
    split = split_ladder(cover, split_steps, seed=seed)
    split_structural = split_ladder(cover, split_steps, seed=seed, rule='structural', graph=graph)
    noise: dict[float, list[dict[int, list[Any]]]] = {}
    for level, _, drawn in noise_draws(cover, nodes, noise_levels, draws=noise_draws_per_level, seed=seed):
        noise.setdefault(level, []).append(drawn)
    if not noise:
        msg = 'noise_levels must hold at least one level above zero. Zero is the reference itself'
        raise ValueError(msg)
    assert_conserved('validate_measure', 'merge', merge, cover)
    assert_conserved('validate_measure', 'split', split, cover)
    assert_conserved('validate_measure', 'split_structural', split_structural, cover)
    assert_conserved('validate_measure', 'noise', [drawn for covers in noise.values() for drawn in covers], cover)

    reference = measure(graph, cover)
    one_community = measure(graph, {0: nodes})
    singletons = measure(graph, dict(enumerate([[node] for node in nodes])))
    ladders = (
        _read('merge', reference, ((f'k={len(c)}', measure(graph, c)) for c in merge)),
        _read('split', reference, ((f'k={len(c)}', measure(graph, c)) for c in split)),
        _read('split_structural', reference, ((f'k={len(c)}', measure(graph, c)) for c in split_structural)),
        _read_noise(
            reference,
            ((f'p={level}', *mean_and_error([measure(graph, c) for c in covers])) for level, covers in noise.items()),
        ),
    )

    # run to k = 1, the merge ladder ends at the one-community cover, so the two scores must agree
    if merge and len(merge[-1]) == 1 and node_set(cover) == set(nodes):
        floor = measure(graph, merge[-1])
        if not math.isclose(floor, one_community, rel_tol=1e-9, abs_tol=1e-12):
            msg = (
                f"the merge ladder's floor scores {floor!r} but the one-community cover scores "
                f'{one_community!r}. Run to k=1 these are the same cover, so the measure is '
                'not a function of the cover alone'
            )
            raise ValueError(msg)

    return ProtocolVerdict(reference=reference, ladders=ladders, one_community=one_community, singletons=singletons)
