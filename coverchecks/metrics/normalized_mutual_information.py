"""Implementation of the normalized mutual information index of Danon et al. (2005)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


def danon_nmi(reference: Mapping[Any, Sequence[Any]], detected: Mapping[Any, Sequence[Any]]) -> float:
    """Return the normalized mutual information index of Danon et al. (2005), as De Meo et al. (2013, Eq. 11) define it.

    From the confusion matrix `N_ij = |A_i & B_j|` between reference communities `A_i` and detected
    ones `B_j`, with row sums `N_i.`, column sums `N_.j`, and total `N`::

        NMI = -2 sum_ij N_ij log(N_ij N / (N_i. N_.j))
              / (sum_i N_i. log(N_i. / N) + sum_j N_.j log(N_.j / N))

    The matrix counts memberships, so a node that no community holds drops out of the score
    rather than counting against it, unless it is passed in as a singleton.

    Returns:
        The NMI in [0, 1], or 0.0 when both covers are a single community, where the formula is 0/0.

    """
    counts: Counter[tuple[int, int]] = Counter()
    where = defaultdict(list)
    for j, members in enumerate(detected.values()):
        for node in members:
            where[node].append(j)
    for i, members in enumerate(reference.values()):
        for node in members:
            for j in where.get(node, ()):
                counts[i, j] += 1
    total = sum(counts.values())
    if not total:
        return 0.0
    rows: Counter[int] = Counter()
    cols: Counter[int] = Counter()
    for (i, j), n in counts.items():
        rows[i] += n
        cols[j] += n
    numerator = -2.0 * sum(n * math.log(n * total / (rows[i] * cols[j])) for (i, j), n in counts.items())
    denominator = sum(n * math.log(n / total) for n in rows.values()) + sum(
        n * math.log(n / total) for n in cols.values()
    )
    return numerator / denominator if denominator else 0.0
