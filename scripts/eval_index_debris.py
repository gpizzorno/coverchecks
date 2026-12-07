#!/usr/bin/env python3
"""Measure the response of Omega and NMI_max to debris, holding the real disagreement fixed.

python scripts/eval_index_debris.py --out runs/index_debris.json

"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import fmean
from typing import Any

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.metrics.omega_index import omega_index
from coverchecks.metrics.overlapping_normalized_mutual_information import overlapping_nmi

SUITE = Path('data/lfr-benchmarks')

# share of the non-fixed communities broken into singletons at each rung
DEBRIS_LEVELS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)

# shares of the fixed communities' members reshuffled
SCRAMBLE_LEVELS = (0.3, 0.6, 1.0)


def _shatter(cover: dict[Any, list[Any]], keep: list[Any], frac: float) -> dict[int, list[Any]]:
    """Break a `frac` share of the communities outside `keep` into singletons."""
    rest = [cid for cid in sorted(cover) if cid not in set(keep)]
    broken = set(rest[: round(frac * len(rest))])
    out: dict[int, list[Any]] = {}
    for cid in sorted(cover):
        if cid in broken:
            for node in cover[cid]:
                out[len(out)] = [node]
        else:
            out[len(out)] = list(cover[cid])
    return out


def _arm(
    truth: dict[Any, list[Any]],
    fixed: list[Any],
    frac: float,
    seed: int,
    scramble: float,
) -> dict[int, list[Any]]:
    """Build one arm: the fixed communities scrambled at `seed`, the rest shattered by `frac`."""
    rng = random.Random(seed)
    pool = [node for cid in fixed for node in truth[cid]]
    keep = round(len(pool) * (1 - scramble))
    head, tail = pool[:keep], pool[keep:]
    rng.shuffle(tail)
    pool = head + tail

    scrambled: dict[Any, list[Any]] = {}
    at = 0
    for cid in fixed:
        size = len(truth[cid])
        scrambled[cid] = sorted(pool[at : at + size])
        at += size
    merged = {**{cid: list(members) for cid, members in truth.items()}, **scrambled}
    return _shatter(merged, fixed, frac)


def _debris_pct(cover: dict[Any, list[Any]]) -> float:
    """Return the share of communities with five or fewer members."""
    return 100.0 * sum(1 for m in cover.values() if len(m) <= 5) / len(cover)  # noqa: PLR2004


def measure(stem: str, n_disagree: int) -> dict[str, Any]:
    """Score both arms of the family on one graph, at every scramble level."""
    benchmark = load_lfr(SUITE / f'{stem}.json.gz')
    truth, nodes = benchmark.ground_truth, sorted(benchmark.graph.nodes())
    fixed = sorted(truth)[:n_disagree]

    shared, reference = [], []
    for frac in DEBRIS_LEVELS:
        for scramble in SCRAMBLE_LEVELS:
            first = _arm(truth, fixed, frac, seed=1, scramble=scramble)
            second = _arm(truth, fixed, frac, seed=2, scramble=scramble)
            shared.append(
                {
                    'debris_frac': frac,
                    'scramble': scramble,
                    'k': len(first),
                    'debris_pct': _debris_pct(first),
                    'omega': omega_index(first, second, nodes=nodes),
                    'nmi_max': overlapping_nmi(first, second, variant='max', nodes=nodes),
                },
            )
        # contrast: the same covers scored against the planted one instead of each other
        against = _shatter(truth, [], frac)
        reference.append(
            {
                'debris_frac': frac,
                'k': len(against),
                'debris_pct': _debris_pct(against),
                'omega': omega_index(truth, against, nodes=nodes),
                'nmi_max': overlapping_nmi(truth, against, variant='max', nodes=nodes),
            },
        )
    return {'stem': stem, 'true_k': len(truth), 'n_nodes': len(nodes), 'shared': shared, 'reference': reference}


def _summary(records: list[dict[str, Any]], arm: str, scramble: float | None = None) -> dict[str, Any]:
    """Return the mean index at the first and last rung, and the number of graphs moving each way."""

    def rungs(record):
        rows = record[arm]
        if scramble is not None:
            rows = [r for r in rows if r['scramble'] == scramble]
        return rows

    first = [rungs(r)[0] for r in records]
    last = [rungs(r)[-1] for r in records]
    return {
        'omega_first': fmean(x['omega'] for x in first),
        'omega_last': fmean(x['omega'] for x in last),
        'nmi_first': fmean(x['nmi_max'] for x in first),
        'nmi_last': fmean(x['nmi_max'] for x in last),
        'debris_pct_last': fmean(x['debris_pct'] for x in last),
        'graphs_opposite': sum(
            1 for a, b in zip(first, last, strict=True) if b['omega'] < a['omega'] and b['nmi_max'] > a['nmi_max']
        ),
        'graphs': len(records),
    }


def main() -> int:
    """Run the family over the suite and write the records."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--pattern',
        default='lfr_mu*_on0_om2',
        help='benchmark stems to measure. The partition subset by default, the '
        'same subset used to build tab:peaks-at-truth',
    )
    parser.add_argument(
        '--disagree',
        type=int,
        default=5,
        help='communities scrambled differently in the two arms, held fixed at every rung',
    )
    parser.add_argument('--out', type=Path, default=Path('runs/index_debris.json'))
    args = parser.parse_args()

    stems = sorted(p.name.removesuffix('.json.gz') for p in SUITE.glob(f'{args.pattern}.json.gz'))
    if not stems:
        msg = f'no benchmark graphs match {args.pattern} in {SUITE}'
        raise FileNotFoundError(msg)

    records = [measure(stem, args.disagree) for stem in stems]
    payload = {
        'n_disagree': args.disagree,
        'debris_levels': list(DEBRIS_LEVELS),
        'scramble_levels': list(SCRAMBLE_LEVELS),
        'shared': {str(s): _summary(records, 'shared', s) for s in SCRAMBLE_LEVELS},
        'reference': _summary(records, 'reference'),
        'graphs': records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))

    for level in SCRAMBLE_LEVELS:
        s = payload['shared'][str(level)]
        print(
            f'shared, scramble={level}: Omega {s["omega_first"]:.4f} -> {s["omega_last"]:.4f}   '
            f'NMI_max {s["nmi_first"]:.4f} -> {s["nmi_last"]:.4f}   '
            f'opposite on {s["graphs_opposite"]}/{s["graphs"]} graphs',
        )
    r = payload['reference']
    print(
        f'reference          : Omega {r["omega_first"]:.4f} -> {r["omega_last"]:.4f}   '
        f'NMI_max {r["nmi_first"]:.4f} -> {r["nmi_last"]:.4f}   '
        f'opposite on {r["graphs_opposite"]}/{r["graphs"]} graphs',
    )
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
