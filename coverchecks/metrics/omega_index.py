"""Implementation of the Omega index of Collins and Dent (1988)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt

from coverchecks.metrics.covers import Cover, _given_universe


def _pair_cooccurrence(cover: Cover, index: dict[Any, int]) -> Counter[tuple[int, int]]:
    """Count, for each unordered node pair, how many communities contain both.

    Pairs are keyed by their positions in ``index``, the smaller first, and only co-occurring
    pairs are stored.
    """
    counts: Counter[tuple[int, int]] = Counter()
    for members in cover.values():
        positions = sorted({index[node] for node in members if node in index})
        for i, pos_i in enumerate(positions):
            for pos_j in positions[i + 1 :]:
                counts[(pos_i, pos_j)] += 1
    return counts


def omega_terms(
    cover_a: Cover,
    cover_b: Cover,
    nodes: list[Any] | None = None,
) -> tuple[float, float]:
    """Return the Omega index's two terms: observed agreement and agreement expected by chance.

    `omega_index` is `(observed - expected) / (1 - expected)` of these, and 1.0 where `expected` is 1.

    Arguments:
        cover_a: Dict mapping community ID -> list of node IDs
        cover_b: Dict mapping community ID -> list of node IDs
        nodes: Node universe, as :func:`omega_index` takes it.

    Returns:
        `(observed, expected)`, or `(1.0, 1.0)` where there are fewer than two nodes.

    """
    node_list = _given_universe(nodes, cover_a, cover_b)
    n_nodes = len(node_list)
    total_pairs = n_nodes * (n_nodes - 1) // 2
    if total_pairs == 0:
        return 1.0, 1.0

    index = {node: i for i, node in enumerate(node_list)}
    counts_a = _pair_cooccurrence(cover_a, index)
    counts_b = _pair_cooccurrence(cover_b, index)

    # pairs in neither count agree at j = 0 and are counted without being enumerated
    touched = set(counts_a) | set(counts_b)
    agreements = total_pairs - len(touched)
    agreements += sum(1 for pair in touched if counts_a.get(pair, 0) == counts_b.get(pair, 0))
    observed = agreements / total_pairs

    # expected agreement under independence
    dist_a: Counter[int] = Counter(counts_a.values())
    dist_b: Counter[int] = Counter(counts_b.values())
    dist_a[0] = total_pairs - len(counts_a)
    dist_b[0] = total_pairs - len(counts_b)
    expected = sum(dist_a.get(j, 0) * dist_b.get(j, 0) for j in set(dist_a) | set(dist_b)) / (total_pairs**2)
    return observed, expected


def _subsets(items: list[Any]) -> list[tuple[Any, ...]]:
    """Return every subset of `items` as a tuple, the empty one included."""
    return [subset for size in range(len(items) + 1) for subset in combinations(items, size)]


def omega_terms_by_moments(
    cover_a: Cover,
    cover_b: Cover,
    nodes: list[Any] | None = None,
) -> tuple[float, float]:
    """Return the Omega index's two terms exactly, from binomial moments instead of node pairs.

    The same two numbers as :func:`omega_terms`, at a cost that does not depend on community size. Both terms
    follow from the table `N[k][l]` of node pairs that share `k` communities in the first cover and `l` in the
    second. Its binomial moments `M[r][s]`, the number of (pair, `r` communities of the first cover both nodes
    share, `s` of the second both share), are the sum over each `r`-subset `R` and `s`-subset `S` of
    `C(n_RS, 2)`, where `n_RS` counts the nodes holding all of `R` and all of `S`. They are counted node by node,
    at a cost of `2^(m_a + m_b)` for a node with `m_a` and `m_b` memberships, and the table is recovered by the
    inverse binomial transform,
    `N[k][l] = sum over r >= k, s >= l of (-1)^(r - k + s - l) C(r, k) C(s, l) M[r][s]`.

    The arithmetic is integer throughout, and the two final divisions are those of :func:`omega_terms`, so the
    two functions agree to the last bit.

    Arguments:
        cover_a: Dict mapping community ID -> list of node IDs.
        cover_b: The cover to compare it with.
        nodes: Node universe, as :func:`omega_index` takes it.

    Returns:
        `(observed, expected)`, or `(1.0, 1.0)` where there are fewer than two nodes.

    """
    node_list = _given_universe(nodes, cover_a, cover_b)
    n_nodes = len(node_list)
    total_pairs = n_nodes * (n_nodes - 1) // 2
    if total_pairs == 0:
        return 1.0, 1.0
    universe = set(node_list)
    held_a, held_b = _membership_sets(cover_a, universe), _membership_sets(cover_b, universe)
    holders: Counter[tuple[tuple[Any, ...], tuple[Any, ...]]] = Counter()
    for node in universe:
        subsets_b = _subsets(sorted(held_b[node], key=repr))
        for subset_a in _subsets(sorted(held_a[node], key=repr)):
            for subset_b in subsets_b:
                holders[(subset_a, subset_b)] += 1
    top_a = max(len(held) for held in held_a.values())
    top_b = max(len(held) for held in held_b.values())
    moments = [[0] * (top_b + 1) for _ in range(top_a + 1)]
    for (subset_a, subset_b), count in holders.items():
        moments[len(subset_a)][len(subset_b)] += count * (count - 1) // 2
    joint = [
        [
            sum(
                (-1) ** (r - k + s - j) * math.comb(r, k) * math.comb(s, j) * moments[r][s]
                for r in range(k, top_a + 1)
                for s in range(j, top_b + 1)
            )
            for j in range(top_b + 1)
        ]
        for k in range(top_a + 1)
    ]
    observed = sum(joint[k][k] for k in range(min(top_a, top_b) + 1)) / total_pairs
    marginal_a = [sum(joint[k]) for k in range(top_a + 1)]
    marginal_b = [sum(joint[k][j] for k in range(top_a + 1)) for j in range(top_b + 1)]
    expected = sum(marginal_a[j] * marginal_b[j] for j in range(min(top_a, top_b) + 1)) / (total_pairs**2)
    return observed, expected


def omega_index(
    cover_a: Cover,
    cover_b: Cover,
    nodes: list[Any] | None = None,
) -> float:
    """Calculate the Omega index between two covers.

    This overlapping generalization of the adjusted Rand index, by Collins and Dent (1988), asks how
    *many* communities two nodes share, and corrects for chance agreement,

        Omega = (Obs - Exp) / (1 - Exp)

    where Obs is the fraction of node pairs sharing the same number of communities in both
    covers, and Exp is that fraction's expectation under independence.

    Arguments:
        cover_a: Dict mapping community ID -> list of node IDs
        cover_b: Dict mapping community ID -> list of node IDs
        nodes: Node universe, by default the union of both covers' nodes. Pass it when a cover may
            omit nodes that should still count.

    Returns:
        Omega, 1.0 for identical covers, near 0.0 for unrelated ones, and negative when
        agreement is worse than chance.

    """
    observed, expected = omega_terms(cover_a, cover_b, nodes)
    if expected >= 1.0:
        # both covers give every pair the same number of shared communities
        # so the correction is undefined
        return 1.0
    return (observed - expected) / (1.0 - expected)


def omega_index_by_moments(
    cover_a: Cover,
    cover_b: Cover,
    nodes: list[Any] | None = None,
) -> float:
    """Return :func:`omega_index` to the last bit, computed from :func:`omega_terms_by_moments`.

    For covers whose largest communities make pair enumeration unaffordable. The arguments are those of
    :func:`omega_index`.
    """
    observed, expected = omega_terms_by_moments(cover_a, cover_b, nodes)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


@dataclass(frozen=True)
class SampledOmega:
    """A sampled estimate of the Omega index, with its bootstrap interval."""

    # point estimate
    omega: float
    # percentile bootstrap interval over the sampled pairs
    low: float
    high: float
    # pairs drawn, and the total in the node universe
    samples: int
    total_pairs: int


def _membership_sets(
    cover: Cover,
    universe: set[Any],
) -> dict[Any, set[int]]:
    """Map each node of `universe` to the communities of `cover` containing it."""
    out: dict[Any, set[int]] = {node: set() for node in universe}
    for community, members in cover.items():
        for node in members:
            if node in universe:
                out[node].add(community)
    return out


def _draw_shared(
    node_list: list[Any],
    memberships_a: dict[Any, set[int]],
    memberships_b: dict[Any, set[int]],
    samples: int,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Draw `samples` distinct-node pairs, returning how many communities each pair shares in each cover."""
    n_nodes = len(node_list)
    first = rng.integers(0, n_nodes, samples)
    offset = rng.integers(1, n_nodes, samples)
    # a non-zero step around the node list gives a distinct partner without rejection
    second = (first + offset) % n_nodes

    sets_a = [memberships_a[node] for node in node_list]
    sets_b = [memberships_b[node] for node in node_list]
    shared_a = np.fromiter(
        (len(sets_a[i] & sets_a[j]) for i, j in zip(first, second, strict=True)), dtype=np.int32, count=samples
    )
    shared_b = np.fromiter(
        (len(sets_b[i] & sets_b[j]) for i, j in zip(first, second, strict=True)), dtype=np.int32, count=samples
    )
    return shared_a, shared_b


def omega_index_sampled(  # noqa: PLR0913
    cover_a: Cover,
    cover_b: Cover,
    nodes: list[Any] | None = None,
    samples: int = 2_000_000,
    seed: int = 42,
    bootstrap: int = 200,
    confidence: float = 0.95,
) -> SampledOmega:
    """Estimate the Omega index by sampling node pairs instead of enumerating them.

    Both terms of the index are pair statistics, so both are estimated from one uniform draw of
    distinct-node pairs, with replacement. The estimate of the observed term is unbiased and that of
    the index consistent, and the interval is a percentile bootstrap over the drawn pairs.

    Arguments:
        cover_a: Dict mapping community ID -> list of node IDs.
        cover_b: The cover to compare it with.
        nodes: Node universe, by default the union of both covers' nodes. Pass it when a cover may
            omit nodes that should still count.
        samples: Pairs to draw.
        seed: Seed of the draw and of the bootstrap.
        bootstrap: Resamples for the interval.
        confidence: Interval mass, 0.95 giving the 2.5th and 97.5th percentiles.

    Returns:
        A :class:`SampledOmega`.

    Raises:
        ValueError: if the node universe holds fewer than two nodes, a cover holds a node outside
            `nodes`, or `samples` is not positive.

    """
    node_list = _given_universe(nodes, cover_a, cover_b)
    n_nodes = len(node_list)
    if n_nodes < 2:  # noqa: PLR2004
        msg = f'need at least two nodes to sample pairs from, got {n_nodes}'
        raise ValueError(msg)
    if samples <= 0:
        msg = f'samples must be positive, got {samples}'
        raise ValueError(msg)

    universe = set(node_list)
    rng = np.random.default_rng(seed)
    shared_a, shared_b = _draw_shared(
        node_list, _membership_sets(cover_a, universe), _membership_sets(cover_b, universe), samples, rng
    )
    width = int(max(shared_a.max(), shared_b.max())) + 1  # ty: ignore[invalid-argument-type]

    def estimate(a: npt.NDArray[np.int32], b: npt.NDArray[np.int32]) -> float:
        """Return Omega over one set of drawn pairs."""
        drawn = a.size
        counts_a = np.bincount(a, minlength=width)
        counts_b = np.bincount(b, minlength=width)
        observed = float((a == b).sum()) / drawn
        expected = float(counts_a @ counts_b) / (drawn**2)
        if expected >= 1.0:
            return 1.0
        return (observed - expected) / (1.0 - expected)

    point = estimate(shared_a, shared_b)
    resampled = np.empty(bootstrap)
    for index in range(bootstrap):
        picked = rng.integers(0, samples, samples)
        resampled[index] = estimate(shared_a[picked], shared_b[picked])
    tail = (1.0 - confidence) / 2.0
    return SampledOmega(
        omega=point,
        low=float(np.quantile(resampled, tail)),
        high=float(np.quantile(resampled, 1.0 - tail)),
        samples=samples,
        total_pairs=n_nodes * (n_nodes - 1) // 2,
    )
