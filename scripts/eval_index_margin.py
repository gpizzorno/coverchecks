#!/usr/bin/env python3
"""Measure OSLOM's margin over the partition baseline under all three accuracy indices.

python scripts/eval_index_margin.py --out runs/index_margin.json
python scripts/eval_index_margin.py --replicated    # ten realizations, both methods from sweeps

"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

RUNS = Path('runs')

# the distance a file's own overlap column may sit from the stem before it counts as a defect
SCALE_TOLERANCE = 1e-6

# below this mixing parameter both methods are still evidence about the graph
DETECTABLE_MU = 0.5

# the three comparative indices
INDICES: tuple[tuple[str, str, str], ...] = (
    ('omega', 'gt_omega_mean', 'gt_omega'),
    ('onmi_max', 'gt_onmi_mean', 'gt_onmi'),
    ('f1', 'gt_f1_mean', 'gt_f1'),
)

# the index used to select the setting
SELECTOR = 'omega'

# ``(label, OSLOM sweep glob, partitioner result file)`` per suite
SUITES: tuple[tuple[str, str, str], ...] = (
    ('om2', 'oslom_lfr_mu*_on*_om2', 'lfr_leiden_baseline.json'),
    ('om3', 'oslom_om3_lfr_mu*_on*_om*', 'om3_leiden_baseline.json'),
)

# the ten-realization reading
REPLICATED: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        'om2',
        (
            'oslom_lfr_mu*_on*_om2',
            'pall_oslom_r[0-9][0-9]_lfr_mu*_on*_om2',
            'poxt_oslom_lfr_mu*_on*_om2',
            'poxt_oslom_r[0-9][0-9]_lfr_mu*_on*_om2',
            'poxt_oslomc_lfr_mu*_on*_om2',
            'poxt_oslomc_r[0-9][0-9]_lfr_mu*_on*_om2',
            'poth_oslom_lfr_mu*_on*_om2',
            'poth_oslom_r[0-9][0-9]_lfr_mu*_on*_om2',
            'potp_oslom_lfr_mu*_on*_om2',
            'potp_oslom_r[0-9][0-9]_lfr_mu*_on*_om2',
            'potp_oslomc_lfr_mu*_on*_om2',
            'potp_oslomc_r[0-9][0-9]_lfr_mu*_on*_om2',
        ),
        (
            'pbase_leiden_lfr_mu*_on*_om2',
            'pall_leiden_r[0-9][0-9]_lfr_mu*_on*_om2',
            'pext_leiden_lfr_mu*_on*_om2',
            'pext_leiden_r[0-9][0-9]_lfr_mu*_on*_om2',
        ),
    ),
    (
        'om3',
        (
            'oslom_om3_lfr_mu*_on*_om*',
            'pall_oslom_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'poxt_oslom_om3_lfr_mu*_on*_om*',
            'poxt_oslom_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'poxt_oslomc_om3_lfr_mu*_on*_om*',
            'poxt_oslomc_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'poth_oslom_om3_lfr_mu*_on*_om*',
            'poth_oslom_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'potp_oslom_om3_lfr_mu*_on*_om*',
            'potp_oslom_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'potp_oslomc_om3_lfr_mu*_on*_om*',
            'potp_oslomc_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
        ),
        (
            'pbase_leiden_om3_lfr_mu*_on*_om*',
            'pall_leiden_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
            'pext_leiden_om3_lfr_mu*_on*_om*',
            'pext_leiden_r[0-9][0-9]_om3_lfr_mu*_on*_om*',
        ),
    ),
)

# the partitioner's setting field
BASELINE_SETTINGS = ('resolution',)

# the number of nodes each planted graph holds
SUITE_NODES = 1000


def _mu(stem: str) -> float:
    """Recover the mixing parameter from a stem such as `om3_lfr_mu30_on100_om3`."""
    match = re.search(r'mu(\d+)', stem)
    if match is None:
        msg = f'no mixing parameter in stem {stem!r}'
        raise ValueError(msg)
    return int(match.group(1)) / 100


def _overlap_pct(stem: str) -> float:
    """Recover the planted overlap from a stem, as a percentage of the graph's nodes."""
    match = re.search(r'on(\d+)', stem)
    if match is None:
        msg = f'no planted overlap in stem {stem!r}'
        raise ValueError(msg)
    return 100 * int(match.group(1)) / SUITE_NODES


def _check_scale(stem: str, recorded: float, source: str, *, fraction: bool) -> None:
    """Fail if a file's own overlap column disagrees with the stem.

    Arguments:
        stem: the benchmark stem, which is the arbiter.
        recorded: the value held by the file.
        source: the label given in the message.
        fraction: whether this source records a fraction rather than a percentage.

    Raises:
        ValueError: if the two disagree once put on the same scale.

    """
    expected = _overlap_pct(stem) / 100 if fraction else _overlap_pct(stem)
    if abs(recorded - expected) > SCALE_TOLERANCE:
        scale = 'a fraction' if fraction else 'a percentage'
        msg = (
            f'{source} records planted overlap {recorded} for {stem}, but the stem says '
            f'{expected} read as {scale}. The two sources of this suite disagree about the '
            'scale, so the stem is the arbiter and a mismatch is a defect, not a rounding.'
        )
        raise ValueError(msg)


def _detector(glob: str | tuple[str, ...]) -> dict[str, dict[str, float]]:
    """Score the detector on every graph of one suite, at the setting chosen by the selector.

    Arguments:
        glob: the suite's run-directory pattern under `runs/`, or several. The partitioner's five-seed sweeps are
            read here too: their rows are seed means like the detector's.

    Returns:
        Stem -> index name -> score, carrying both the matched reading and each index's own best
        under the key `f'{index}_own'`.

    """
    out: dict[str, dict[str, float]] = {}
    patterns = (glob,) if isinstance(glob, str) else glob
    # every sweep of a graph pooled into one grid
    by_stem: dict[str, list[dict[str, str]]] = defaultdict(list)
    for run_dir in sorted({d for pattern in patterns for d in RUNS.glob(pattern)}):
        results = run_dir / 'results.csv'
        if not results.exists():
            continue
        rows = list(csv.DictReader(results.open()))
        # drop the pre-weighting arms, keeping the control
        rows = [
            r
            for r in rows
            if 'werw_arm' not in r or "'werw': 'none'" in r['werw_arm'] or '"werw": "none"' in r['werw_arm']
        ]
        if not rows:
            continue
        _check_scale(rows[0]['graph_label'], float(rows[0]['gt_overlap_pct']), str(results), fraction=False)
        by_stem[rows[0]['graph_label']] += rows
    for stem, rows in by_stem.items():
        selector = next(column for name, column, _ in INDICES if name == SELECTOR)
        chosen = max(rows, key=lambda r: float(r[selector]))
        scores = {name: float(chosen[column]) for name, column, _ in INDICES}
        scores |= {f'{name}_own': max(float(r[column]) for r in rows) for name, column, _ in INDICES}
        out[stem] = scores
    return out


def _baseline(name: str) -> dict[str, dict[str, float]]:
    """Score the partitioner on every graph of one suite, the same two ways."""
    records = json.loads((RUNS / name).read_text())
    by_graph: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_graph[row['stem']].append(row)
    out: dict[str, dict[str, float]] = {}
    for stem, rows in by_graph.items():
        _check_scale(stem, float(rows[0]['planted_overlap']), name, fraction=True)
        by_setting: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_setting[tuple(row[k] for k in BASELINE_SETTINGS)].append(row)
        selector = next(column for name_, _, column in INDICES if name_ == SELECTOR)
        means = {
            setting: {column: st.fmean(float(r[column]) for r in group) for _, _, column in INDICES}
            for setting, group in by_setting.items()
        }
        chosen = max(means.values(), key=lambda m: m[selector])
        scores = {name_: chosen[column] for name_, _, column in INDICES}
        scores |= {f'{name_}_own': max(m[column] for m in means.values()) for name_, _, column in INDICES}
        out[stem] = scores
    return out


def _rows(suite: str, glob: str | tuple[str, ...], baseline_file: str | tuple[str, ...]) -> list[dict[str, Any]]:
    """Pair the two methods graph by graph on one suite, below the competence boundary."""
    detector = _detector(glob)
    baseline = _baseline(baseline_file) if isinstance(baseline_file, str) else _detector(baseline_file)
    missing = set(detector) ^ set(baseline)
    if missing:
        msg = (
            f'{suite}: {sorted(missing)} carry a score for one method and not the other. The '
            'margin is paired on the graph, so an unmatched stem would drop out of one arm '
            'and not the other and shift the mean without failing.'
        )
        raise ValueError(msg)
    rows = []
    for stem in sorted(detector):
        if _mu(stem) > DETECTABLE_MU:
            continue
        row = {'suite': suite, 'stem': stem, 'mu': _mu(stem), 'planted_overlap': _overlap_pct(stem)}
        for name, _, _ in INDICES:
            for key in (name, f'{name}_own'):
                row[f'margin_{key}'] = detector[stem][key] - baseline[stem][key]
                row[f'detector_{key}'] = detector[stem][key]
                row[f'baseline_{key}'] = baseline[stem][key]
        rows.append(row)
    return rows


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average the paired per-graph margins within each suite and overlap level."""
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row['suite'], row['planted_overlap'])].append(row)
    out = []
    for (suite, overlap), group in sorted(grouped.items()):
        cell = {'suite': suite, 'planted_overlap': overlap, 'graphs': len(group)}
        for name, _, _ in INDICES:
            for key in (name, f'{name}_own'):
                margins = [row[f'margin_{key}'] for row in group]
                cell[f'margin_{key}'] = st.fmean(margins)
                # the sign count and the spread
                cell[f'positive_{key}'] = sum(m > 0 for m in margins)
                cell[f'margin_sd_{key}'] = st.stdev(margins) if len(margins) > 1 else 0.0
                cell[f'margin_min_{key}'] = min(margins)
            cell[f'detector_{name}'] = st.fmean(row[f'detector_{name}'] for row in group)
            cell[f'baseline_{name}'] = st.fmean(row[f'baseline_{name}'] for row in group)
        out.append(cell)
    return out


def _turns(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Report, per suite and index, whether the margin turns back at the highest overlap level."""
    out = []
    for suite in dict.fromkeys(cell['suite'] for cell in summary):
        cells = sorted((c for c in summary if c['suite'] == suite), key=lambda c: c['planted_overlap'])
        for name, _, _ in INDICES:
            series = [cell[f'margin_{name}'] for cell in cells]
            # overlap level 0 is at ceiling for both methods on this side of the boundary
            opened = series[1:]
            out.append(
                {
                    'suite': suite,
                    'index': name,
                    'levels': [cell['planted_overlap'] for cell in cells],
                    'margins': series,
                    'peak_at': cells[1:][opened.index(max(opened))]['planted_overlap'],
                    'turns': opened[-1] < max(opened),
                    'monotone': all(a < b for a, b in pairwise(opened)),
                    'final': opened[-1],
                    'peak': max(opened),
                },
            )
    return out


def main() -> int:
    """Read the margin under three indices and write the result file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--replicated', action='store_true', help='every realization, both methods from sweeps')
    args = parser.parse_args()
    suites = REPLICATED if args.replicated else SUITES
    args.out = args.out or RUNS / ('index_margin_replicated.json' if args.replicated else 'index_margin.json')

    rows: list[dict[str, Any]] = []
    for suite, glob, baseline_file in suites:
        suite_rows = _rows(suite, glob, baseline_file)
        print(f'  {suite:<5} {len(suite_rows):>3} graphs at mu <= {DETECTABLE_MU}')
        rows += suite_rows

    summary, turns = _summary(rows), _turns(_summary(rows))
    for entry in turns:
        shape = 'turns' if entry['turns'] else ('monotone' if entry['monotone'] else 'flat')
        margins = '  '.join(f'{m:+.4f}' for m in entry['margins'])
        print(f'  {entry["suite"]:<5} {entry["index"]:<9} {margins}   {shape}')

    args.out.write_text(
        json.dumps(
            {
                'selector': SELECTOR,
                'detectable_mu': DETECTABLE_MU,
                'indices': [name for name, _, _ in INDICES],
                'suites': [suite for suite, _, _ in suites],
                'rows': rows,
                'summary': summary,
                'turns': turns,
            },
            indent=1,
        ),
    )
    print(f'Wrote {args.out} ({len(rows)} graphs, {len(summary)} cells)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
