#!/usr/bin/env python3
"""Test whether the quality measures peak at the planted cover.

python scripts/validate_quality_measures.py [--out runs/quality_validation.json]

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.metrics.constant_potts_model import cpm_components, cpm_truth_window
from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity
from coverchecks.metrics.overlapping_modularity import _belonging_factor, modularity_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo

# the ladders and their invariants live in the package
from coverchecks.validation import (
    NOISE_LEVELS,
    SPLIT_STEPS,
    merge_ladder,
    noise_ladder,
    split_ladder,
)
from coverchecks.validation import (
    assert_conserved as _assert_conserved,
)
from coverchecks.validation import (
    is_partition as _is_partition,
)
from coverchecks.validation import (
    node_set as _node_set,
)

# the form of Nicosia's `F` used by default in `modularity_ov`
NICOSIA_BELONGING = 'product'

SUITE = Path('data/lfr-benchmarks')

# seeds for the random-merge control
RANDOM_MERGE_SEEDS = (1, 2, 3)


def measures(graph: nx.DiGraph, cover: dict[int, list[Any]]) -> dict[str, float]:
    """Score one cover with every measure under test, and record its two CPM counts."""
    cpm_e, cpm_p = cpm_components(graph, cover)
    return {
        'Q_dwo': modularity_dwo(graph, cover),
        'Q_ov': modularity_ov(graph, cover),
        'DQ': directed_modularity(graph, cover),
        'LQ': linkrank_modularity(graph, cover),
        'CPM_E': cpm_e,
        'CPM_P': cpm_p,
    }


def cpm_windows(record: dict[str, Any]) -> dict[str, list[float | None]]:
    """Return the CPM resolutions at which the truth beats every rung, per pair of ladders.

    `merge+split` is the window against the merge and random-split ladders. `merge+structural`
    against the merge and structural-split ladders. Infinity is written as None.
    """
    truth = (record['truth']['CPM_E'], record['truth']['CPM_P'])
    windows = {}
    for label, split in (('merge+split', 'split'), ('merge+structural', 'split_structural')):
        rungs = [(r['CPM_E'], r['CPM_P']) for r in [*record['merge'], *record.get(split, [])]]
        low, high = cpm_truth_window(truth, rungs)
        windows[label] = [None if math.isinf(low) else low, None if math.isinf(high) else high]
    return windows


def null_terms(graph: nx.DiGraph, cover: dict[Any, list[Any]]) -> dict[str, float]:
    """Return Nicosia's null term against Newman's, on the same cover."""
    nodes = list(graph.nodes())
    n = len(nodes)
    m = graph.number_of_edges()
    if not n or not m:
        return {'newman_null': 0.0, 'nicosia_null': 0.0, 'null_ratio': float('nan'), 'mean_size_fraction': 0.0}

    factor = _belonging_factor(NICOSIA_BELONGING)
    memberships: dict[Any, int] = dict.fromkeys(nodes, 0)
    for members in cover.values():
        for node in members:
            if node in memberships:
                memberships[node] += 1

    out_deg = dict(graph.out_degree())
    in_deg = dict(graph.in_degree())
    newman = nicosia = 0.0
    fractions = []
    for members in cover.values():
        member_set = {node for node in members if node in memberships}
        if not member_set:
            continue
        # a_ic is 1/|C_i| for a member under the uniform assumption, 0 otherwise
        f_of = {node: factor(1.0 / memberships[node]) for node in member_set}
        fbar = sum(f_of.values()) / n
        newman += (sum(out_deg[i] for i in member_set) * sum(in_deg[j] for j in member_set)) / m
        nicosia += (
            (fbar**2)
            * (sum(f_of[i] * out_deg[i] for i in member_set) * sum(f_of[j] * in_deg[j] for j in member_set))
            / m
        )
        fractions.append(len(member_set) / n)

    return {
        'newman_null': round(newman, 4),
        'nicosia_null': round(nicosia, 4),
        'null_ratio': round(nicosia / newman, 8) if newman else float('nan'),
        'mean_size_fraction': round(sum(fractions) / len(fractions), 6) if fractions else 0.0,
    }


# whether the random-merge ladders are also walked from an overlapping reference
RANDOM_MERGES_ON_EVERY_COVER = False


def evaluate(
    stem: str,
    graph: nx.DiGraph | None = None,
    truth: dict[Any, list[Any]] | None = None,
) -> dict[str, Any] | None:
    """Run all three ladders on one benchmark graph."""
    if graph is None or truth is None:
        benchmark = load_lfr(SUITE / f'{stem}.json.gz')
        graph, truth = benchmark.graph, benchmark.ground_truth
    if not isinstance(graph, nx.DiGraph):
        return None
    nodes = sorted(graph.nodes())
    true_k = len(truth)

    # the merge ladder runs to k = 1
    merge = merge_ladder(truth, true_k - 1)
    split = split_ladder(truth, SPLIT_STEPS, seed=42)
    split_structural = split_ladder(truth, SPLIT_STEPS, seed=42, rule='structural', graph=graph)
    noise = {lvl: noise_ladder(truth, nodes, lvl, seed=42) for lvl in NOISE_LEVELS}

    _assert_conserved(stem, 'merge', merge, truth)
    _assert_conserved(stem, 'split', split, truth)
    _assert_conserved(stem, 'split_structural', split_structural, truth)
    _assert_conserved(stem, 'noise', list(noise.values()), truth)

    single = measures(graph, {0: nodes})
    record: dict[str, Any] = {
        'stem': stem,
        'n_nodes': graph.number_of_nodes(),
        'true_k': true_k,
        'truth_is_partition': _is_partition(truth),
        'truth': measures(graph, truth),
        'nulls': null_terms(graph, truth),
        'degenerate': {
            'single': single,
            'singletons': measures(graph, dict(enumerate([[n] for n in nodes]))),
        },
        'ladders': {
            'merge_rule': 'smallest',
            'merge_floor': len(merge[-1]) if merge else true_k,
            'split_steps': SPLIT_STEPS,
            'split_rules': ['random', 'structural'],
        },
        'merge': [{'k': len(c), **measures(graph, c)} for c in merge],
        'split': [{'k': len(c), **measures(graph, c)} for c in split],
        'split_structural': [{'k': len(c), **measures(graph, c)} for c in split_structural],
        'noise': [{'level': lvl, **measures(graph, c)} for lvl, c in noise.items()],
        'merge_random': [
            {
                'seed': seed,
                'rungs': [
                    {'k': len(c), **measures(graph, c)}
                    for c in merge_ladder(truth, true_k - 1, rule='random', seed=seed)
                ],
            }
            for seed in (RANDOM_MERGE_SEEDS if _is_partition(truth) or RANDOM_MERGES_ON_EVERY_COVER else ())
        ],
    }

    record['cpm_window'] = cpm_windows(record)

    # a merge ladder run to k = 1 ends at the one-community cover scored independently by
    # `degenerate.single`, so the two must agree
    if merge and _node_set(truth) == set(nodes):
        floor = record['merge'][-1]
        for name, value in single.items():
            if not math.isclose(floor[name], value, rel_tol=1e-9, abs_tol=1e-12):
                msg = (
                    f"{stem}: the merge ladder's last rung (k={floor['k']}) scores {name} at "
                    f'{floor[name]!r}, but the single-community degenerate cover scores '
                    f'{value!r}. Run to k=1 these are the same cover.'
                )
                raise ValueError(msg)
    return record


def summarise(records: list[dict[str, Any]]) -> None:
    """Report, per measure, the number of graphs on which the truth is the argmax over each ladder."""
    names = ['Q_dwo', 'Q_ov', 'DQ', 'LQ']
    print(f'\n{len(records)} benchmark graphs\n')

    header = (
        f'{"measure":>8} | {"peaks at truth":>14} | {"merge":>7} | {"split":>7} | '
        f'{"split*":>7} | {"beats degenerate":>16}'
    )
    print(header)
    print('-' * len(header))
    for name in names:
        peak = merge_ok = split_ok = structural_ok = degen_ok = 0
        for r in records:
            t = r['truth'][name]
            m = [row[name] for row in r['merge']]
            s = [row[name] for row in r['split']]
            if t >= max([*m, *s], default=float('-inf')):
                peak += 1
            if t >= max(m, default=float('-inf')):
                merge_ok += 1
            if t >= max(s, default=float('-inf')):
                split_ok += 1
            structural = [row[name] for row in r.get('split_structural', [])]
            if t >= max(structural, default=float('-inf')):
                structural_ok += 1
            if t > max(r['degenerate']['single'][name], r['degenerate']['singletons'][name]):
                degen_ok += 1
        total = len(records)
        print(
            f'{name:>8} | {peak:>6}/{total:<7} | {merge_ok:>3}/{total:<3} | '
            f'{split_ok:>3}/{total:<3} | {structural_ok:>3}/{total:<3} | '
            f'{degen_ok:>8}/{total:<7}',
        )

    print('\n  peaks at truth   = truth scores >= every merged AND every split cover')
    print('  merge / split    = truth scores >= every cover on that ladder alone')
    print('  split*           = the same for the structural split ladder')
    print('  beats degenerate = truth scores strictly above one-community and all-singleton covers')
    _summarise_cpm(records)


def _summarise_cpm(records: list[dict[str, Any]]) -> None:
    """Report the number of graphs on which some CPM resolution puts the truth on top, and whether one does on all."""
    print('\n  CPM (constant Potts model): a resolution at which the truth beats every rung')
    for label in ('merge+split', 'merge+structural'):
        for subset, rows in (
            ('all', records),
            ('partition truths', [r for r in records if r.get('truth_is_partition')]),
        ):
            windows = [r['cpm_window'][label] for r in rows if 'cpm_window' in r]
            if not windows:
                continue
            bounds = [(lo if lo is not None else math.inf, hi if hi is not None else math.inf) for lo, hi in windows]
            open_ = sum(1 for lo, hi in bounds if lo <= hi)
            common_lo, common_hi = max(lo for lo, _ in bounds), min(hi for _, hi in bounds)
            common = f'[{common_lo:.4g}, {common_hi:.4g}]' if common_lo <= common_hi else 'none'
            print(f'    {label:<17} {subset:<17} {open_:>4}/{len(windows):<4} graphs. One resolution for all: {common}')


def _lfr_records(index: str = 'index.json', suite: Path = SUITE) -> list[dict[str, Any]]:
    """Return records for a directed LFR suite: the original 36 graphs, or a replicate's index."""
    records = []
    for entry in json.loads((suite / index).read_text()):
        if suite == SUITE:
            record = evaluate(entry['stem'])
        else:
            benchmark = load_lfr(suite / f'{entry["stem"]}.json.gz')
            record = evaluate(entry['stem'], benchmark.graph, benchmark.ground_truth)
        if record is None:
            continue
        record.update(
            {k: entry.get(k) for k in ('requested_mu', 'realised_mu', 'overlap_pct', 'realisation', 'source_stem')},
        )
        records.append(record)
        print(
            f'  {entry["stem"]:<24} k={record["true_k"]:<4} '
            f'Q_dwo={record["truth"]["Q_dwo"]:.4f}  Q_ov={record["truth"]["Q_ov"]:.4f}',
        )
    return records


def _sbm_records(index: str = 'sbm_index.json') -> list[dict[str, Any]]:
    """Return records for the block-model suite."""
    from coverchecks.benchmarks import SBM_DIR  # noqa: PLC0415
    from coverchecks.benchmarks.sbm import load_sbm  # noqa: PLC0415

    root = SUITE.parent / SBM_DIR
    records = []
    for entry in json.loads((root / index).read_text()):
        benchmark = load_sbm(root / f'{entry["stem"]}.json.gz')
        record = evaluate(entry['stem'], benchmark.graph, benchmark.ground_truth)
        if record is None:
            continue
        record.update(
            {k: entry.get(k) for k in ('requested_mu', 'realised_mu', 'overlap_pct', 'realisation', 'source_stem')},
        )
        record['family'] = 'sbm'
        records.append(record)
        print(f'  {entry["stem"]:<28} k={record["true_k"]:<4} Q_ov={record["truth"]["Q_ov"]:.4f}')
    return records


def _dblp_records(subsample_dir: Path, expect: int | None = None) -> list[dict[str, Any]]:
    """Return records for the DBLP co-authorship subsamples (overlap-only control).

    Arguments:
        subsample_dir: directory of `dblp_*seed*.json.gz` subsamples.
        expect: refuse unless exactly this many subsamples are found.

    Raises:
        SystemExit: if the directory is empty, or holds a number other than `expect`.

    """
    from coverchecks.benchmarks.dblp import load_subsample  # noqa: PLC0415

    # matches both the original `dblp_seed*` naming and the `dblp_k<target>_seed*`
    # written by the granularity sweep
    paths = sorted(Path(subsample_dir).glob('dblp_*seed*.json.gz'))
    if expect is not None and len(paths) != expect:
        found = ', '.join(p.name.removesuffix('.json.gz') for p in paths) or '<none>'
        msg = (
            f'expected {expect} DBLP subsamples in {subsample_dir} and found {len(paths)}: '
            f'{found}. The glob matches every naming used by this project, so a directory '
            'holding another suite will be measured without complaint—pass the directory '
            'used to build this control, or --expect the number actually wanted.'
        )
        raise SystemExit(msg)
    if not paths:
        msg = f'no DBLP subsamples in {subsample_dir}. Build them first:\n    python scripts/build_dblp.py'
        raise SystemExit(msg)
    records = []
    for path in paths:
        sample = load_subsample(path)
        record = evaluate(path.stem.removesuffix('.json'), sample.graph, sample.ground_truth)
        if record is None:
            continue
        stats = sample.stats()
        record.update(
            {'requested_mu': None, 'realised_mu': None, 'overlap_pct': stats['overlap_pct'], 'family': 'dblp'},
        )
        records.append(record)
        print(
            f'  {path.stem:<24} k={record["true_k"]:<4} '
            f'Q_dwo={record["truth"]["Q_dwo"]:.4f}  Q_ov={record["truth"]["Q_ov"]:.4f}',
        )
    return records


def main() -> int:
    """Run the validation over a benchmark family and write the raw records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--family',
        choices=['lfr', 'sbm', 'dblp'],
        default='lfr',
        help='lfr = a directed LFR suite, sbm = the block-model suite, dblp = the overlap-only control',
    )
    parser.add_argument(
        '--index',
        default=None,
        help="suite index for lfr or sbm, e.g. r01_index.json or om3_index.json. Default: the family's original suite",
    )
    parser.add_argument('--large', action='store_true', help='read the LFR index from data/lfr-large')
    parser.add_argument('--subsample-dir', type=Path, default=Path('data/dblp-subsamples'))
    parser.add_argument(
        '--expect',
        type=int,
        default=None,
        help='refuse unless exactly this many DBLP subsamples are found. See _dblp_records for why',
    )
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    if args.out is None:
        if args.index is not None:
            args.out = Path(f'runs/quality_validation_{args.index.removesuffix(".json")}.json')
        else:
            args.out = Path(
                f'runs/quality_validation_{args.family}.json'
                if args.family != 'lfr'
                else 'runs/quality_validation.json',
            )

    if args.family == 'lfr':
        records = _lfr_records(args.index or 'index.json', SUITE.parent / 'lfr-large' if args.large else SUITE)
    elif args.family == 'sbm':
        records = _sbm_records(args.index or 'sbm_index.json')
    else:
        records = _dblp_records(args.subsample_dir, args.expect)

    summarise(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=1))
    print(f'\nWrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
