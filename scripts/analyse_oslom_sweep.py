#!/usr/bin/env python3
"""Analyse the OSLOM configuration sweeps in `runs/oslom_*`, and optionally write the record.

    python scripts/analyse_oslom_sweep.py

Reads the 41 collected run directories written by the cluster sweep and prints five tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from coverchecks.cover_store import cover_file
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.scoring import _score_against_reference

# communities below this many members are debris on real data, not structure
REAL_DATA_SIZE_FLOOR = 20

# `BAND` is the mixing range the wiki-topcats subsamples occupy
# `DETECTABLE_MU` bounds the range OSLOM's wins are confined to
BAND = (0.3, 0.65)
DETECTABLE_MU = 0.5
HARD_MU = 0.5


def load_lfr() -> pd.DataFrame:
    """Load the 36 LFR run directories, unpacking the WERW arm bundle into columns."""
    frames = []
    for path in sorted(Path('runs').glob('oslom_lfr_*/results.csv')):
        frame = pd.read_csv(path)
        stem = path.parent.name.removeprefix('oslom_')
        match = re.match(r'lfr_mu(\d+)_on(\d+)_om(\d+)', stem)
        assert match is not None
        frame['mu'] = int(match.group(1)) / 100
        frame['on'] = int(match.group(2))
        frame['stem'] = stem
        frames.append(frame)
    frame = pd.concat(frames)
    arms = frame['werw_arm'].apply(lambda s: json.loads(s.replace("'", '"')))
    frame['werw'] = arms.apply(lambda a: a['werw'])
    frame['armlab'] = arms.apply(
        lambda a: (
            'none'
            if a['werw'] == 'none'
            else f'{a["werw"]}/{a["werw_traversal"]}/k{a["werw_kappa"]}/{a["werw_source"]}'
        ),
    )
    return frame


def coverage_is_inert(frame: pd.DataFrame) -> None:
    """Print accuracy across the full range of `-cp` (coverage), control arm only."""
    print('== 11.1  -cp (coverage) across its full range, werw=none')
    control = frame[frame.werw == 'none']
    table = control.groupby('coverage').agg(
        gt_omega_all=('gt_omega_mean', 'mean'),
        k=('detected_n_communities', 'mean'),
    )
    table['gt_omega_band'] = control[control.mu <= DETECTABLE_MU].groupby('coverage')['gt_omega_mean'].mean()
    print(table.round(4).to_string())
    print(f'  spread in gt_Omega (mu <= 0.5): {np.ptp(table.gt_omega_band):.4f}')
    print(f'  spread in community count:      {np.ptp(table.k):.2f}\n')


def werw_arms_hurt(frame: pd.DataFrame) -> None:
    """Print each WERW arm paired against the control on the same graph, threshold and coverage."""
    print('== 11.2  WERW arms, paired against werw=none')
    key = ['stem', 'threshold', 'coverage']
    for label, subset in (('all graphs', frame), (f'mu >= {HARD_MU}', frame[frame.mu >= HARD_MU])):
        base = subset[subset.werw == 'none'].set_index(key)['gt_omega_mean']
        print(f'  -- {label}')
        for arm in sorted(a for a in subset.armlab.unique() if a != 'none'):
            scores = subset[subset.armlab == arm].set_index(key)['gt_omega_mean']
            delta = (scores - base).dropna()
            print(
                f'     {arm:<34} mean {delta.mean():+.4f}  wins {(delta > 0).sum():>3} / losses {(delta < 0).sum():>3}',
            )
    print()


def versus_leiden(frame: pd.DataFrame) -> None:
    """Print OSLOM against Leiden on the whole suite and on subsets by mixing."""
    print('== 11.3-11.4  OSLOM vs Leiden, mean over seeds then max over settings')
    control = frame[frame.werw == 'none']
    oslom = (
        control.groupby('stem')
        .agg(
            mu=('mu', 'first'),
            on=('on', 'first'),
            score=('gt_omega_mean', 'max'),
        )
        .reset_index()
    )
    leiden = pd.DataFrame(json.loads(Path('runs/lfr_leiden_baseline.json').read_text()))
    leiden = leiden.groupby('stem').gt_omega.max().rename('leiden').reset_index()
    merged = oslom.merge(leiden, on='stem')

    subsets = {
        'all 36 graphs': merged.mu <= 1.0,
        f'band mu in {list(BAND)}': (merged.mu >= BAND[0]) & (merged.mu <= BAND[1]),
        f'mu <= {DETECTABLE_MU}': merged.mu <= DETECTABLE_MU,
        f'mu <= {DETECTABLE_MU}, overlapping only': (merged.mu <= DETECTABLE_MU) & (merged.on > 0),
    }
    for label, mask in subsets.items():
        group = merged[mask]
        delta = group.score - group.leiden
        _, pvalue = stats.wilcoxon(group.score, group.leiden)
        print(
            f'  {label:<30} n={len(group):>2}  OSLOM {group.score.mean():.4f}  '
            f'Leiden {group.leiden.mean():.4f}  margin {delta.mean():+.4f}  '
            f'wins {(delta > 0).sum()}/{(delta != 0).sum()}  p={pvalue:.4f}',
        )
    print()


def wikitopcats_size_floor() -> None:
    """Re-score the wiki-topcats covers under a size floor; needs the covers, not just the CSV."""
    print('== 11.5  wiki-topcats: is the fragmentation debris or collapse?')
    totals = defaultdict(list)
    for sub in [f'sub{i:02d}' for i in range(5)]:
        run_dir = f'runs/oslom_wt_{sub}'
        truth = load_ground_truth(f'wikitopcats:{sub}', 'data')
        nodes = sorted(load_dataset(f'wikitopcats:{sub}', 'data').nodes())
        results = pd.read_csv(f'{run_dir}/results.csv')
        best = results.sort_values('gt_omega_mean', ascending=False).iloc[0]
        raw = json.loads(
            cover_file(run_dir, best.combination_id).read_text(),
        )
        node_to_comms = raw[0] if isinstance(raw, list) else raw

        # JSON object keys are always strings; the graph's nodes are not. Without this cast no
        # node matches the ground truth and every score is 0.0000.
        cast = type(nodes[0])
        communities = defaultdict(list)
        for node, labels in node_to_comms.items():
            for label in labels:
                communities[label].append(cast(node))
        for floor in (1, 5, REAL_DATA_SIZE_FLOOR, 50):
            kept = {c: m for c, m in communities.items() if len(m) >= floor}
            assert truth is not None
            scored = _score_against_reference(kept, truth, nodes)
            totals[floor].append((len(kept), scored['f1'], scored['omega'], scored['onmi']))

    print(f'  {"floor":>6} {"k":>6} {"F1":>8} {"Omega":>8} {"ONMI":>8}   (planted k = 52-60)')
    for floor, values in totals.items():
        array = np.array(values)
        print(
            f'  {floor:>6} {array[:, 0].mean():>6.0f} {array[:, 1].mean():>8.4f} '
            f'{array[:, 2].mean():>8.4f} {array[:, 3].mean():>8.4f}',
        )
    print('\n  SLPA (runs/aggregated_wtc, 240 settings) for comparison:')
    slpa = pd.read_csv('runs/aggregated_wtc/summary_with_ci.csv')
    for stat in ('max', 'median'):
        print(
            f'    best-of-240 {stat:<7} F1 {getattr(slpa["gt_f1_mean_mean"], stat)():.4f}  '
            f'Omega {getattr(slpa["gt_omega_mean_mean"], stat)():.4f}  '
            f'ONMI {getattr(slpa["gt_onmi_mean_mean"], stat)():.4f}',
        )
    print()


def _spread(records: list[dict[str, Any]], axis: str, score: str) -> dict[str, Any]:
    """Range of mean score across one parameter axis, holding nothing else fixed.

    Arguments:
        records: rows carrying `axis` and `score`.
        axis: the parameter to vary.
        score: the accuracy column.

    Returns:
        The axis's levels, the mean at each, and the range across them.

    """
    by_level: dict[Any, list[float]] = defaultdict(list)
    for record in records:
        by_level[record[axis]].append(float(record[score]))
    means = {level: sum(v) / len(v) for level, v in sorted(by_level.items())}
    return {
        'axis': axis,
        'levels': len(means),
        'low': min(means.values()),
        'high': max(means.values()),
        'spread': max(means.values()) - min(means.values()),
    }


# the weighted suite's depth `(runs, higher_runs)`, as `coverchecks.report.sources.WEIGHTED_SUITE_DEPTH`
WEIGHTED_DEPTH = (10.0, 50.0)


#: the two-membership LFR suite at 1,000 nodes: 36 graphs in ten realisations
LFR_GRAPHS = 360


def oslom_grid() -> dict[str, dict[tuple[float, float], float]]:
    """Return OSLOM's accuracy at every setting of every graph of the LFR suite, from the sweeps the comparison pools.

    The comparison's own pooling (`compare_methods.SUITES['lfr-om2-replicated']`): the first sweep and its replicates
    (`oslom_`, `pall_oslom_`) and every continuation of the grid (`poxt_`, `poth_`, `potp_`), the control arm only, each
    setting once per graph.

    Returns:
        Graph label -> (threshold, coverage) -> mean accuracy over seeds.

    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compare_methods  # noqa: PLC0415

    globs = compare_methods.SUITES['lfr-om2-replicated']['sweep']['OSLOM']
    grid: dict[str, dict[tuple[float, float], float]] = {}
    for label, run_dirs in compare_methods.by_graph(Path('runs'), globs).items():
        cells = grid.setdefault(label, {})
        for run_dir in run_dirs:
            rows = compare_methods._control_rows(list(csv.DictReader((run_dir / 'results.csv').open())))  # noqa: SLF001
            for row in rows:
                key = (float(row['threshold']), float(row['coverage']))
                if key in cells:
                    msg = f'{label}: setting {key} measured twice ({run_dir.name})'
                    raise SystemExit(msg)
                cells[key] = float(row['gt_omega_mean'])
    thresholds = {t for cells in grid.values() for t, _ in cells}
    coverages = {c for cells in grid.values() for _, c in cells}
    incomplete = [label for label, cells in grid.items() if len(cells) != len(thresholds) * len(coverages)]
    if len(grid) != LFR_GRAPHS or incomplete:
        msg = f'expected the full grid on {LFR_GRAPHS} graphs, found {len(grid)} graphs, {len(incomplete)} incomplete'
        raise SystemExit(msg)
    return grid


def _grid_records(
    grid: dict[str, dict[tuple[float, float], float]],
    *,
    first_only: bool = False,
) -> list[dict[str, Any]]:
    """Flatten :func:`oslom_grid`, every realisation or realisation 0 alone (labels without an `rNN_` prefix)."""
    return [
        {'threshold': threshold, 'coverage': coverage, 'gt_omega_mean': score}
        for label, cells in grid.items()
        if not (first_only and re.match(r'r\d\d_', label))
        for (threshold, coverage), score in cells.items()
    ]


def replicated_inertness(grid: dict[str, dict[tuple[float, float], float]]) -> dict[str, list[dict[str, Any]]]:
    """Return the same spreads over every realisation of both suites, on OSLOM's full grid.

    The unweighted suite is OSLOM's whole grid as the comparison pools it (:func:`oslom_grid`), each setting a mean over
    five seeds; the weighted suite is `runs/weighted_battery.json` at depth 10/50, both configurations, each setting a
    mean over twenty seeds, on its own grid of 15 settings. The first realisation's spreads stay under `inertness`.
    """
    control = _grid_records(grid)
    battery = json.loads(Path('runs/weighted_battery.json').read_text())
    accuracy = battery['fields'].index('accuracy')
    weighted: dict[str, list[dict[str, Any]]] = {'unweighted': [], 'weighted': []}
    for cell in battery['cells']:
        setting = cell['setting']
        if cell['method'] != 'OSLOM' or (setting['runs'], setting['higher_runs']) != WEIGHTED_DEPTH:
            continue
        for arm, records in weighted.items():
            records.append(
                {
                    'threshold': setting['threshold'],
                    'coverage': setting['coverage'],
                    'gt_omega': float(cell[arm][accuracy]),
                },
            )
    # every setting of every weighted graph realisation
    if any(len(records) != 15 * 160 for records in weighted.values()):
        msg = f'expected every setting of every weighted realisation, found {[len(r) for r in weighted.values()]}'
        raise SystemExit(msg)
    return {
        'unweighted suite': [_spread(control, axis, 'gt_omega_mean') for axis in ('threshold', 'coverage')],
        **{
            f'weighted suite, {arm}': [_spread(records, axis, 'gt_omega') for axis in ('threshold', 'coverage')]
            for arm, records in weighted.items()
        },
    }


# the stratum at which De Meo et al. report the scheme's gain (`sources.WERW_STRATA`).
REPORTED_MU = 0.6


def unit_weight_arm(frame: pd.DataFrame) -> dict[str, Any]:
    """Pair the study's missing arm, unit weights through the weighted configuration, against its control.

    The `runs/puw_oslom_*` sweeps run the study's 15 settings on its 36 graphs twice, unweighted and on unit weights,
    at the study's five seeds and depth. Unit weights carry no information and no variance, so what they cost is the
    cost of passing weights at all, which separates the scheme's weights from the method's weighted code path.

    The sweeps rerun the control so that the arm is paired within one run. The rerun must equal the study's own
    control, row for row, for the arm to stand in the table beside variants paired with the study's control; it is
    refused otherwise.

    Arguments:
        frame: the study's sweep, as :func:`load_lfr` returns it.

    Returns:
        The arm's record in the form of a `werw_arms` entry, with its differences by mixing range and the mean
        community count and overlap of both arms.

    """
    key = ['stem', 'threshold', 'coverage']
    frames = []
    for path in sorted(Path('runs').glob('puw_oslom_*/results.csv')):
        part = pd.read_csv(path)
        part['stem'] = path.parent.name.removeprefix('puw_oslom_')
        part['mu'] = int(re.match(r'lfr_mu(\d+)_', part['stem'].iloc[0]).group(1)) / 100  # ty: ignore[missing-union-attribute]
        frames.append(part)
    if not frames:
        msg = 'no runs/puw_oslom_* sweeps: planted-unit-weights has not been collected'
        raise FileNotFoundError(msg)
    rows = pd.concat(frames)
    control = rows[rows.weights == 'none'].set_index(key)
    unit = rows[rows.weights == 'constant'].set_index(key)
    study = frame[frame.werw == 'none'].set_index(key)
    columns = ['gt_omega_mean', 'detected_n_communities', 'overlap_mean']
    if len(control) != len(study) or not np.array_equal(
        control.loc[study.index, columns].to_numpy(),
        study[columns].to_numpy(),
    ):
        msg = "the rerun control differs from the study's: pair the arm with the rerun and say so in the comparison"
        raise ValueError(msg)

    def paired(keep: pd.Series) -> dict[str, Any]:
        delta = (unit.loc[keep.to_numpy(), 'gt_omega_mean'] - control['gt_omega_mean']).dropna()
        both = {name: arm.loc[delta.index] for name, arm in (('unit', unit), ('control', control))}
        return {
            'pairs': len(delta),
            'mean_delta': float(delta.mean()),
            'median_delta': float(delta.median()),
            'wins': int((delta > 0).sum()),
            'losses': int((delta < 0).sum()),
            **{
                f'{quantity}_{name}': float(arm[column].mean())
                for name, arm in both.items()
                for quantity, column in (('communities', 'detected_n_communities'), ('overlap_pct', 'overlap_mean'))
            },
        }

    whole = paired(unit.mu >= 0)
    return {
        'arm': 'unit weights',
        **{name: whole[name] for name in ('pairs', 'mean_delta', 'median_delta', 'wins', 'losses')},
        'mean_delta_hard': paired(unit.mu >= HARD_MU)['mean_delta'],
        'control_rows_equal_to_the_study': len(control),
        'by_mu': {
            'all': whole,
            f'mu >= {HARD_MU}': paired(unit.mu >= HARD_MU),
            f'mu = {REPORTED_MU}': paired(unit.mu == REPORTED_MU),
            f'mu <= {HARD_MU}': paired(unit.mu <= HARD_MU),
            'mu >= 0.7': paired(unit.mu >= 0.7),  # noqa: PLR2004
        },
    }


def configuration_record(frame: pd.DataFrame) -> dict[str, Any]:
    """Collect information about configuring the detector.

    Arguments:
        frame: the LFR sweep, as :func:`load_lfr` returns it.

    Returns:
        A JSON-serialisable record of the WERW arms and the parameter spreads.

    """
    key = ['stem', 'threshold', 'coverage']
    base = frame[frame.werw == 'none'].set_index(key)['gt_omega_mean']
    arms = []
    for arm in sorted(a for a in frame.armlab.unique() if a != 'none'):
        delta = (frame[frame.armlab == arm].set_index(key)['gt_omega_mean'] - base).dropna()
        hard = frame[(frame.armlab == arm) & (frame.mu >= HARD_MU)].set_index(key)['gt_omega_mean']
        hard_delta = (hard - base).dropna()
        arms.append(
            {
                'arm': arm,
                'pairs': len(delta),
                'mean_delta': float(delta.mean()),
                'median_delta': float(delta.median()),
                'wins': int((delta > 0).sum()),
                'losses': int((delta < 0).sum()),
                'mean_delta_hard': float(hard_delta.mean()),
                # the mean number of communities the variant returned
                'communities': float(
                    frame[frame.armlab == arm].set_index(key).loc[delta.index, 'detected_n_communities'].mean(),
                ),
                'communities_control': float(
                    frame[frame.werw == 'none'].set_index(key).loc[delta.index, 'detected_n_communities'].mean(),
                ),
            },
        )

    # realisation 0 over OSLOM's whole grid
    grid = oslom_grid()
    control = _grid_records(grid, first_only=True)
    weighted = json.loads(Path('runs/wlfr_oslom.json').read_text())
    return {
        'werw_arms': sorted(arms, key=lambda a: a['mean_delta']),
        'werw_reference': arms[0]['arm'] if arms else None,
        # unit weights at the study's settings
        'unit_weight_arm': unit_weight_arm(frame),
        'inertness': {
            'unweighted suite': [_spread(control, axis, 'gt_omega_mean') for axis in ('threshold', 'coverage')],
            **{
                f'weighted suite, {arm}': [
                    _spread([r for r in weighted if r['arm'] == arm], axis, 'gt_omega')
                    for axis in ('threshold', 'coverage')
                ]
                for arm in sorted({r['arm'] for r in weighted})
            },
        },
        'inertness_replicated': replicated_inertness(grid),
        # the same spreads on the two real corpora with a reference
        'inertness_real': {
            corpus: [_spread(records, axis, score) for axis in ('threshold', 'coverage')]
            for corpus, records in _real_settings().items()
            for score in ('gt_omega_mean',)
        },
    }


def _real_settings() -> dict[str, list[dict[str, Any]]]:
    """OSLOM's control-arm settings on email-Eu-core and on wiki-topcats (averaged over subsamples)."""
    import csv  # noqa: PLC0415

    def control(path: Path) -> list[dict[str, Any]]:
        rows = list(csv.DictReader(path.open()))
        return [r for r in rows if "'werw': 'none'" in r.get('werw_arm', "'werw': 'none'")]

    eu = [
        {**r, 'threshold': float(r['threshold']), 'coverage': float(r['coverage'])}
        for r in control(Path('runs/eu_oslom/results.csv'))
    ]
    grouped: dict[tuple[float, float], list[float]] = defaultdict(list)
    for path in sorted(Path('runs').glob('oslom_wt_sub*/results.csv')):
        for row in control(path):
            grouped[float(row['threshold']), float(row['coverage'])].append(float(row['gt_omega_mean']))
    wiki = [{'threshold': t, 'coverage': c, 'gt_omega_mean': sum(v) / len(v)} for (t, c), v in grouped.items()]
    return {'email-Eu-core': eu, 'wiki-topcats': wiki}


def main() -> int:
    """Print every table, and optionally write the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help='also write the configuration record',
    )
    args = parser.parse_args()

    frame = load_lfr()
    print(f'{len(frame)} LFR rows over {frame.stem.nunique()} graphs, {frame.armlab.nunique()} WERW arms\n')
    coverage_is_inert(frame)
    werw_arms_hurt(frame)
    versus_leiden(frame)
    wikitopcats_size_floor()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(configuration_record(frame), indent=1) + '\n')
        print(f'Wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
