#!/usr/bin/env python3
"""Score every method on a planted suite under one matched selection protocol.

python scripts/compare_methods.py [--out runs/method_comparison.json]

"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from coverchecks.methods.cpmd import MIN_K

# a setting's identity: its parameter values, normalized so a flat file and a sweep's CSV agree
SettingKey = tuple[tuple[str, Any], ...]

#: the fields that identify a *setting* as opposed to a repeat, per method
SETTING_KEYS: dict[str, tuple[str, ...]] = {
    'Leiden': ('resolution',),
    'CD-DAWN': ('rho0', 'theta0'),
    'ego-splitting': ('local', 'min_community_size', 'resolution'),
}

# the planted families to score
SUITES: dict[str, dict[str, Any]] = {
    'lfr-om2': {
        'out': 'method_comparison.json',
        'flat': {
            'lfr_leiden_baseline.json': 'Leiden',
            'lfr_cddawn.json': 'CD-DAWN',
            'lfr_egosplit.json': 'ego-splitting',
        },
        'sweep': {'SLPA': 'lfr_mu*_on*_om2', 'OSLOM': 'oslom_lfr_mu*_on*_om2'},
        'description': 'directed LFR, overlapping nodes in exactly two communities',
    },
    'lfr-om3': {
        'out': 'method_comparison_om3.json',
        'flat': {
            'om3_leiden_baseline.json': 'Leiden',
            'om3_cddawn.json': 'CD-DAWN',
            'om3_egosplit.json': 'ego-splitting',
        },
        # `om3_lfr_mu*_on*_om*`, not `*_om3`. The generator sets the membership cap back to 2
        # when `on == 0`, so nine of the 36 stems end `_om2`
        'sweep': {'SLPA': 'om3_lfr_mu*_on*_om*', 'OSLOM': 'oslom_om3_lfr_mu*_on*_om*'},
        'description': 'directed LFR, overlapping nodes in three communities',
    },
    'sbm': {
        'out': 'method_comparison_sbm.json',
        'flat': {
            'sbm_leiden_baseline.json': 'Leiden',
            'sbm_cddawn.json': 'CD-DAWN',
            'sbm_egosplit.json': 'ego-splitting',
        },
        'sweep': {'SLPA': 'sbm_mu*_on*_om*', 'OSLOM': 'oslom_sbm_mu*_on*_om*'},
        'description': 'directed degree-corrected block model, overlapping memberships',
    },
}

# the sweeps that continue each method's grid past the edge it was selected at
EXTENDED = {
    'SLPA': ('pext_slpa',),
    'Leiden': ('pext_leiden',),
    'ego-splitting': ('pext_egosplit',),
    'CD-DAWN': ('pext_cddawn', 'pext_cddawnr'),
    'OSLOM': ('poxt_oslom', 'poxt_oslomc', 'poth_oslom', 'potp_oslom', 'potp_oslomc'),
}


# directed clique percolation and link communities
FAMILY_SWEEPS = {'CPMd': 'pfam_cpmd', 'link communities': 'pfam_linkcomm', 'CoDA': 'pcoda_coda'}
# the two controls, on every planted suite and size
SECOND_BASELINE_SWEEPS = {'Infomap': 'pinfn_infomap', 'DC-SBM': 'pdcs_dcsbm'}


def _families(stems: str, replicate: str) -> dict[str, list[str]]:
    """Return the sweeps pooled by every suite under one prefix: the two families, CoDA, and the two controls."""
    return {
        method: [f'{prefix}_{stems}', f'{prefix}_{replicate}']
        for method, prefix in {**FAMILY_SWEEPS, **SECOND_BASELINE_SWEEPS}.items()
    }


def _extension(method: str, stems: str, replicate: str) -> list[str]:
    """Return the sweeps that continue one method's grid, for realization 0 and the replicates."""
    return [f'{name}_{pattern}' for name in EXTENDED.get(method, ()) for pattern in (stems, replicate)]


def _replicated(stems: str, description: str, out: str, *, extended: bool = False) -> dict[str, Any]:
    """Return a suite pooling realization 0 with every replicate `r01`..`r99`."""
    replicate = f'r[0-9][0-9]_{stems}'
    baselines = {'Leiden': 'leiden', 'ego-splitting': 'egosplit', 'CD-DAWN': 'cddawn'}
    sweep = {
        'OSLOM': [f'oslom_{stems}', f'pall_oslom_{replicate}'],
        'SLPA': [stems, f'pall_slpa_{replicate}'],
        **{method: [f'pbase_{name}_{stems}', f'pall_{name}_{replicate}'] for method, name in baselines.items()},
        **_families(stems, replicate),
    }
    return {
        'out': out,
        'flat': {},
        'sweep': {
            method: globs + (_extension(method, stems, replicate) if extended else [])
            for method, globs in sweep.items()
        },
        'description': f'{description}, every realization pooled'
        + (', grids extended past their edges' if extended else ''),
    }


SUITES.update(
    {
        'lfr-om2-replicated': _replicated(
            'lfr_mu*_on*_om2',
            SUITES['lfr-om2']['description'],
            'method_comparison_replicated.json',
            extended=True,
        ),
        'lfr-om3-replicated': _replicated(
            'om3_lfr_mu*_on*_om*',
            SUITES['lfr-om3']['description'],
            'method_comparison_om3_replicated.json',
            extended=True,
        ),
        'sbm-replicated': _replicated(
            'sbm_mu*_on*_om*',
            SUITES['sbm']['description'],
            'method_comparison_sbm_replicated.json',
            extended=True,
        ),
    },
)


def _campaign(  # noqa: PLR0913
    stems: str,
    description: str,
    out: str,
    *,
    oslom: tuple[str, ...] = ('pall_oslom',),
    scaled: bool = False,
    extended: bool = False,
    continued: bool = False,
) -> dict[str, Any]:
    """Return a family built only by one campaign, every realization in its `pall_*` sweeps.

    Arguments:
        stems: the glob matched by every realization-0 stem of the family.
        description: the text describing the family, for the output file.
        out: the file written under `runs/`.
        oslom: OSLOM's sweeps (prefix and name).
        scaled: pool Leiden's and ego-splitting's resolution grids scaled by n / 1,000 (`pscl_`), and their
            continuation above and below (`psxt_`)
        extended: pool each 1,000-node grid with its continuation (:data:`EXTENDED`).
        continued: pool OSLOM's threshold and ego-splitting's resolution continued past their tops at 10,000 nodes
            (`psed_`, campaign `planted-scaled-edges`).

    """
    replicate = f'r[0-9][0-9]_{stems}'
    sweeps = {
        'OSLOM': oslom,
        'SLPA': ('pall_slpa',),
        'CD-DAWN': ('pall_cddawn',),
        **{
            method: tuple(f'{prefix}_{name}' for prefix in (('pall', 'pscl', 'psxt') if scaled else ('pall',)))
            for method, name in (('Leiden', 'leiden'), ('ego-splitting', 'egosplit'))
        },
    }
    if continued:
        sweeps['OSLOM'] = (*sweeps['OSLOM'], 'psed_oslom')
        sweeps['ego-splitting'] = (*sweeps['ego-splitting'], 'psed_egosplit')
    return {
        'out': out,
        'flat': {},
        'sweep': {
            **{
                method: [f'{sweep}_{pattern}' for sweep in names for pattern in (stems, replicate)]
                + (_extension(method, stems, replicate) if extended else [])
                for method, names in sweeps.items()
            },
            **_families(stems, replicate),
        },
        'description': f'{description}, every realization pooled'
        + (', grids extended past their edges' if extended else ''),
    }


SUITES.update(
    {
        # `om4_lfr_mu*_on*_om*`: as for om=3, the generator sets the cap back to 2 where no overlap is planted, so
        # the zero-overlap controls end `_om2`
        'lfr-om4-replicated': _campaign(
            'om4_lfr_mu*_on*_om*',
            'directed LFR, overlapping nodes in four communities',
            'method_comparison_om4_replicated.json',
            extended=True,
        ),
        'lfr-om5-replicated': _campaign(
            'om5_lfr_mu*_on*_om*',
            'directed LFR, overlapping nodes in five communities',
            'method_comparison_om5_replicated.json',
            extended=True,
        ),
        # the two-membership family at 10,000 nodes (five realizations, the full grid) and at 50,000 (three
        # realizations, mu <= 0.6)
        'lfr10k-replicated': _campaign(
            'lfr10k_lfr_mu*_on*_om2',
            'directed LFR at 10,000 nodes, two memberships',
            'method_comparison_lfr10k_replicated.json',
            scaled=True,
            continued=True,
        ),
        'lfr50k-replicated': _campaign(
            'lfr50k_lfr_mu*_on*_om2',
            'directed LFR at 50,000 nodes, two memberships',
            'method_comparison_lfr50k_replicated.json',
            oslom=('pall_oslomdef', 'posl_oslom', 'posl_oslomt'),
            scaled=True,
        ),
    },
)


# every method of the 1,000-node comparison and the baseline on the undirected projection of the two-membership LFR suite
UNDIRECTED_SLUGS = {
    'OSLOM': 'oslom',
    'SLPA': 'slpa',
    'ego-splitting': 'egosplit',
    'CD-DAWN': 'cddawn',
    'CPMd': 'cpmd',
    'link communities': 'linkcomm',
    'CoDA': 'coda',
    'Leiden': 'leiden',
}


def _undirected(stems: str, description: str, out: str) -> dict[str, Any]:
    """Return the undirected projection of one planted suite, realization 0 and the replicates under one prefix."""
    replicate = f'r[0-9][0-9]_{stems}'
    return {
        'out': out,
        'flat': {},
        'sweep': {
            method: [f'pund_{slug}_{stems}', f'pund_{slug}_{replicate}'] for method, slug in UNDIRECTED_SLUGS.items()
        },
        'description': f'{description}, projected to undirected graphs, every realization pooled',
    }


SUITES.update(
    {
        'lfr-om2-undirected': _undirected(
            'lfr_mu*_on*_om2',
            SUITES['lfr-om2']['description'],
            'method_comparison_undirected.json',
        ),
    },
)


# the two-membership suite rebuilt at the wiki-topcats subsamples' density (`build_lfr.py --average-degree 5 --prefix deg5_`)
SPARSE_SLUGS = {**UNDIRECTED_SLUGS, 'Infomap': 'infomap', 'DC-SBM': 'dcsbm'}


def _sparse(stems: str, description: str, out: str) -> dict[str, Any]:
    """Return the sparse suite, realization 0 and the replicates under one prefix."""
    replicate = f'r[0-9][0-9]_{stems}'
    return {
        'out': out,
        'flat': {},
        'sweep': {method: [f'psp_{slug}_{stems}', f'psp_{slug}_{replicate}'] for method, slug in SPARSE_SLUGS.items()},
        'description': f'{description}, every realization pooled',
    }


SUITES.update(
    {
        'lfr-sparse-replicated': _sparse(
            'deg5_lfr_mu*_on*_om2',
            'directed LFR, overlapping nodes in two communities, at a requested mean degree of five',
            'method_comparison_sparse_replicated.json',
        ),
    },
)


def _realdata(stems: str, description: str, out: str) -> dict[str, Any]:
    """Return the configurations run on the real graphs, on one planted family."""
    replicate = f'r[0-9][0-9]_{stems}'
    return {
        'out': out,
        'flat': {},
        'sweep': {
            'OSLOM': [f'rcfg_oslomd3_{stems}', f'rcfg_oslomd3_{replicate}'],
            'SLPA': [f'rcfg_slparaw_{stems}', f'rcfg_slparaw_{replicate}'],
        },
        'description': f'{description}, under the configurations run on the real graphs',
    }


SUITES.update(
    {
        'lfr-om2-realdata': _realdata(
            'lfr_mu*_on*_om2',
            SUITES['lfr-om2']['description'],
            'method_comparison_realdata.json',
        ),
        'lfr-om3-realdata': _realdata(
            'om3_lfr_mu*_on*_om*',
            SUITES['lfr-om3']['description'],
            'method_comparison_om3_realdata.json',
        ),
        'sbm-realdata': _realdata(
            'sbm_mu*_on*_om*',
            SUITES['sbm']['description'],
            'method_comparison_sbm_realdata.json',
        ),
    },
)

#: the column holding the planted overlap in each sweep
OVERLAP_FIELD = 'gt_overlap_pct'


# each method's documented default setting, for the `default` protocol
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    'OSLOM': {'threshold': 0.1, 'coverage': 0.5},
    'Leiden': {'resolution': 1.0},
    'ego-splitting': {'local': 'components', 'min_community_size': 3.0, 'resolution': 1.0},
    'CD-DAWN': {'rho0': 0.3, 'theta0': 0.4},
    'SLPA': {'threshold': 0.1, 'min_community_size': 10.0, 'use_dlpa_weights': False},
    # CPMd's k by the no-giant rule of Palla et al. (2005, p. 817), and link communities cut at
    # maximal partition density (Ahn et al. 2010), factor 1 of their relative cuts
    'CPMd': {'k_rule': 'no-giant'},
    'link communities': {'factor': 1.0},
    # CoDA: the stock driver's `-c:100` (`examples/coda/coda.cpp`), a fixed K, beside the grid of K = n / divisor
    'CoDA': {'k_rule': 'fixed', 'k': 100},
    # Infomap: the authors' defaults, Markov time 1 (the map equation without a scaled flow) and one trial
    'Infomap': {'markov_time': 1.0, 'num_trials': 1},
}

# methods with a default chosen on each graph by the method's own criterion, not fixed
DEFAULT_BY_CRITERION: dict[str, str] = {'DC-SBM': 'dcsbm_dl_mean'}

# the reductions written beside each other (`oracle` is the matched protocol)
PROTOCOLS = {
    'gt_omega': 'matched: mean over seeds, then the best setting for this graph',
    'gt_omega_heldout_graph': "held out: the setting that is best on average over the suite's "
    'other graphs, scored on this one',
    'gt_omega_heldout_mu': 'held out by mixing: the setting best on average over the graphs at '
    'other mixing parameters, scored on this one',
    'gt_omega_default': "the method's documented default setting (DEFAULT_SETTINGS), or for a method in "
    'DEFAULT_BY_CRITERION the setting its own criterion prefers on the graph',
    'gt_omega_median_setting': 'the median over settings of the mean over seeds',
}


def _norm(value: Any) -> Any:
    """Normalize a parameter value so a JSON number and its CSV rendering compare equal."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value)
    if text in ('True', 'False'):
        return text == 'True'
    try:
        return float(text)
    except ValueError:
        return text


def _key(row: dict[str, Any], names: tuple[str, ...] | list[str]) -> SettingKey:
    return tuple(sorted((name, _norm(row[name])) for name in names))


def _setting_names(grid: dict[str, list[Any]]) -> list[str]:
    """Return the parameter names that identify a setting of a sweep, bundles expanded."""
    names: list[str] = []
    for key, values in grid.items():
        if key == 'werw_arm':
            continue
        if key.endswith('_arm') and values and isinstance(values[0], dict):
            names.extend(sorted({name for bundle in values for name in bundle}))
        else:
            names.append(key)
    return sorted(set(names))


def _realisation(stem: str) -> int:
    """Return the replicate of a stem: `r03_lfr_...` is 3, an original stem is 0."""
    match = re.match(r'r(\d+)_', stem)
    return int(match.group(1)) if match else 0


def _parameter_set(stem: str) -> str:
    """Return the stem without its replicate prefix: every realization of one design point shares it."""
    return re.sub(r'^r\d+_', '', stem)


def _run_dirs(runs: Path, globs: str | list[str]) -> list[Path]:
    """Return the run directories matching one glob or several, sorted and without duplicates."""
    patterns = [globs] if isinstance(globs, str) else globs
    return sorted({path for pattern in patterns for path in runs.glob(pattern)})


def by_graph(runs: Path, globs: str | list[str]) -> dict[str, tuple[Path, ...]]:
    """Return every sweep of each graph, keyed by its label, in :func:`_run_dirs` order."""
    found: dict[str, list[Path]] = {}
    for run_dir in _run_dirs(runs, globs):
        found.setdefault(json.loads((run_dir / 'manifest.json').read_text())['graph_label'], []).append(run_dir)
    return {stem: tuple(dirs) for stem, dirs in found.items()}


def selected_row(run_dirs: tuple[Path, ...] | Path, field: str = 'gt_omega_mean') -> tuple[dict[str, str], Path]:
    """Return the matched protocol's selected setting across one graph's sweeps, and the sweep holding its covers."""
    dirs = (run_dirs,) if isinstance(run_dirs, Path) else run_dirs
    rows = [
        (row, run_dir)
        for run_dir in dirs
        for row in _control_rows(list(csv.DictReader((run_dir / 'results.csv').open())))
        if row.get(field)
    ]
    return max(rows, key=lambda pair: float(pair[0][field]))


def _matched(rows: list[dict[str, Any]], setting_keys: tuple[str, ...]) -> float:
    """Mean over seeds within each setting, then the best setting.

    Arguments:
        rows: every record for one method on one graph.
        setting_keys: the fields that distinguish a setting from a repeat.

    Returns:
        The method's score on that graph under the matched protocol.

    """
    by_setting: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        by_setting[tuple(row[k] for k in setting_keys)].append(float(row['gt_omega']))
    return max(sum(scores) / len(scores) for scores in by_setting.values())


# the other two accuracy indices, recorded at the setting selected by Omega and at their own best
OTHER_INDICES = ('onmi', 'f1')


def _other_indices(by_setting: dict[Any, dict[str, float]]) -> dict[str, float]:
    """Return NMI_max and F1 at the Omega-selected setting, and each at its own best.

    Arguments:
        by_setting: setting -> seed means of `omega`, `onmi`, and `f1`.

    Returns:
        `gt_<index>_at_omega` and `gt_<index>` for each index of :data:`OTHER_INDICES`. Where
        settings tie on Omega a reader cannot tell them apart, so the tied settings are averaged.

    """
    top = max(means['omega'] for means in by_setting.values())
    tied = [means for means in by_setting.values() if means['omega'] == top]
    out = {}
    for index in OTHER_INDICES:
        out[f'gt_{index}_at_omega'] = sum(means[index] for means in tied) / len(tied)
        out[f'gt_{index}'] = max(means[index] for means in by_setting.values())
    return out


def _selected(by_setting: dict[SettingKey, tuple[float, float]]) -> dict[str, Any]:
    """Return the setting selected by the matched protocol and the communities it returns.

    Arguments:
        by_setting: setting -> (seed-mean Omega, seed-mean community count).

    Returns:
        `selected_setting` (the first of any settings tied on Omega) and `k_selected` (averaged over the tied).

    """
    top = max(omega for omega, _ in by_setting.values())
    tied = sorted((key for key, (omega, _) in by_setting.items() if omega == top), key=repr)
    return {'selected_setting': dict(tied[0]), 'k_selected': sum(by_setting[key][1] for key in tied) / len(tied)}


def _lottery(rows: list[dict[str, Any]], field: str = 'gt_omega') -> float:
    """Score a graph under the unmatched protocol: the best single run, seeds and settings pooled.

    Arguments:
        rows: every record for one method on one graph.
        field: the column holding a single run's score.

    Returns:
        The maximum over every record.

    """
    return max(float(row[field]) for row in rows)


def _read_flat(runs: Path, flat: dict[str, str]) -> list[dict[str, Any]]:
    """Score the methods with their results in single JSON files."""
    out = []
    for name, method in flat.items():
        setting_keys = SETTING_KEYS[method]
        path = runs / name
        if not path.exists():
            print(f'  warning: {path} missing, skipping {method}')
            continue
        records = json.loads(path.read_text())
        by_graph: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in records:
            by_graph[row['stem']].append(row)
        for stem, rows in by_graph.items():
            seeds: dict[SettingKey, list[float]] = defaultdict(list)
            counts: dict[SettingKey, list[float]] = defaultdict(list)
            indices: dict[SettingKey, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for row in rows:
                seeds[_key(row, setting_keys)].append(float(row['gt_omega']))
                counts[_key(row, setting_keys)].append(float(row['k']))
                for index in ('omega', *OTHER_INDICES):
                    indices[_key(row, setting_keys)][index].append(float(row[f'gt_{index}']))
            out.append(
                {
                    'method': method,
                    'stem': stem,
                    'mu': _mu(stem),
                    'planted_overlap': float(rows[0]['planted_overlap']),
                    'gt_omega': _matched(rows, setting_keys),
                    'gt_omega_lottery': _lottery(rows),
                    'k': sum(float(r['k']) for r in rows) / len(rows),
                    **_selected(
                        {key: (sum(v) / len(v), sum(counts[key]) / len(counts[key])) for key, v in seeds.items()},
                    ),
                    'settings': len({tuple(r[k] for k in setting_keys) for r in rows}),
                    'runs': len(rows),
                    '_by_setting': {key: sum(v) / len(v) for key, v in seeds.items()},
                    **_other_indices({key: {i: sum(v) / len(v) for i, v in by.items()} for key, by in indices.items()}),
                },
            )
        print(f'  {method:<14} {len(by_graph):>3} graphs')
    return out


def _control_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop the WERW pre-weighting arms, keeping the control.

    The WERW arms are a different configuration of the same method. Maximizing over them would let a
    method tested in more configurations win on that alone, the same error guarded against by the seed protocol,
    one level up.
    """
    if not rows or 'werw_arm' not in rows[0]:
        return rows
    return [r for r in rows if "'werw': 'none'" in r['werw_arm'] or '"werw": "none"' in r['werw_arm']]


#: the large-graph cells, scored exactly (`scripts/score_exact_accuracy.py`)
EXACT_ACCURACY = 'omega_exact_large.json'


def _exact_accuracy(runs: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Return (run dir, combination id) -> the exact record, or nothing where the file has not been written."""
    path = runs / EXACT_ACCURACY
    if not path.exists():
        return {}
    return {(cell['run_dir'], cell['combination_id']): cell for cell in json.loads(path.read_text())['cells']}


def _complete(rows: list[dict[str, str]], run_dir: Path, exact: dict[tuple[str, str], dict[str, Any]]) -> None:
    """Replace a sampled cell's accuracy with its exact value where one was scored, in place."""
    for row in rows:
        record = exact.get((run_dir.name, row.get('combination_id', '')))
        if record is None:
            continue
        if record['seeds'] != int(float(row['n_seeds'])):
            msg = f'{run_dir.name} {row["combination_id"]}: {record["seeds"]} exact seeds for {row["n_seeds"]}'
            raise ValueError(msg)
        row['gt_omega_mean'], row['gt_omega_max'] = repr(record['gt_omega_mean']), repr(record['gt_omega_max'])
        row['gt_omega_sampled_seeds'] = '0'


def _read_sweeps(runs: Path, sweep: dict[str, str]) -> list[dict[str, Any]]:
    """Score the methods with their results in per-graph sweep directories."""
    out = []
    exact = _exact_accuracy(runs)
    for method, glob in sweep.items():
        overlap_field = OVERLAP_FIELD
        # one record per method and graph
        by_stem: dict[str, tuple[list[dict[str, Any]], list[str]]] = {}
        for run_dir in _run_dirs(runs, glob):
            results = run_dir / 'results.csv'
            if not results.exists():
                continue
            rows = _control_rows(list(csv.DictReader(results.open())))
            if not rows:
                continue
            _complete(rows, run_dir, exact)
            stem = rows[0]['graph_label']
            names = _setting_names(json.loads((run_dir / 'manifest.json').read_text())['grid'])
            if stem in by_stem:
                earlier, earlier_names = by_stem[stem]
                if set(earlier_names) != set(names):
                    msg = f'{method} on {stem}: sweeps over different parameters ({earlier_names}, {names})'
                    raise ValueError(msg)
                keys = [_key(r, names) for r in earlier + rows]
                if len(set(keys)) != len(keys):
                    msg = f'{method} on {stem}: a setting ran in two sweeps ({run_dir.name})'
                    raise ValueError(msg)
                rows = earlier + rows
            by_stem[stem] = (rows, names)
        # a pooled grid that returned in part would maximize over more settings on some graphs than on others
        counts = collections.Counter(len(rows) for rows, _ in by_stem.values())
        if len(counts) > 1:
            msg = f'{method}: graphs scored over different numbers of settings ({dict(counts)}). A sweep is incomplete'
            raise ValueError(msg)
        for stem, (rows, names) in by_stem.items():
            out.append(
                {
                    '_by_setting': {_key(r, names): float(r['gt_omega_mean']) for r in rows},
                    '_sampled': {_key(r, names) for r in rows if float(r.get('gt_omega_sampled_seeds') or 0) > 0},
                    '_criterion': (
                        {_key(r, names): float(r[DEFAULT_BY_CRITERION[method]]) for r in rows}
                        if method in DEFAULT_BY_CRITERION
                        else {}
                    ),
                    'method': method,
                    'stem': stem,
                    'mu': _mu(stem),
                    'planted_overlap': float(rows[0][overlap_field]),
                    'gt_omega': max(float(r['gt_omega_mean']) for r in rows),
                    # the sweep engine has already reduced the seeds, so the best *single* run of a
                    # setting is `gt_omega_max`
                    'gt_omega_lottery': _lottery(rows, 'gt_omega_max'),
                    'k': sum(float(r['detected_n_communities']) for r in rows) / len(rows),
                    **_selected(
                        {_key(r, names): (float(r['gt_omega_mean']), float(r['detected_n_communities'])) for r in rows},
                    ),
                    'settings': len(rows),
                    'runs': sum(int(r['n_seeds']) for r in rows),
                    **_other_indices(
                        {
                            _key(r, names): {i: float(r[f'gt_{i}_mean']) for i in ('omega', *OTHER_INDICES)}
                            for r in rows
                        },
                    ),
                },
            )
        print(f'  {method:<14} {len(by_stem):>3} graphs')
    return out


def _default_key(method: str, keys: set[SettingKey]) -> SettingKey | None:
    """Return the one setting matching the method's documented default, or None if the grid lacks it.

    Raises:
        ValueError: if the default matches more than one setting, which would make it ambiguous.

    """
    wanted = DEFAULT_SETTINGS.get(method)
    if not wanted:
        return None
    matches = [key for key in keys if all(dict(key).get(name) == _norm(value) for name, value in wanted.items())]
    if len(matches) > 1:
        msg = f'{method}: the default {wanted} matches {len(matches)} settings'
        raise ValueError(msg)
    return matches[0] if matches else None


def _best_on(graphs: list[dict[str, Any]], candidates: list[SettingKey]) -> SettingKey | None:
    """Return the setting with the highest mean score over `graphs`. Ties go to the first sorted."""
    if not graphs:
        return None
    return max(candidates, key=lambda key: sum(g['_by_setting'][key] for g in graphs) / len(graphs))


def add_protocols(rows: list[dict[str, Any]]) -> list[str]:
    """Add the held-out, default, and median-setting reductions beside the oracle.

    Arguments:
        rows: one per method and graph, produced by the readers.

    Returns:
        Warnings: methods with a default setting missing from their grid.

    """
    warnings: list[str] = []
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row['method']].append(row)
    for method, graphs in by_method.items():
        common = sorted(set.intersection(*(set(g['_by_setting']) for g in graphs)), key=repr)
        default = _default_key(method, set(common))
        if default is None and method in DEFAULT_SETTINGS:
            warnings.append(f'{method}: default {DEFAULT_SETTINGS[method]} is not in its grid')
        for graph in graphs:
            scores = graph['_by_setting']
            others = [g for g in graphs if _parameter_set(g['stem']) != _parameter_set(graph['stem'])]
            other_mu = [g for g in graphs if g['mu'] != graph['mu']]
            chosen = _best_on(others, common)
            chosen_mu = _best_on(other_mu, common)
            graph['gt_omega_heldout_graph'] = scores[chosen] if chosen is not None else None
            graph['gt_omega_heldout_mu'] = scores[chosen_mu] if chosen_mu is not None else None
            if method in DEFAULT_BY_CRITERION:
                # per graph, the setting preferred by the method's own criterion (smallest)
                default = min(common, key=lambda key, graph=graph: graph['_criterion'][key])
            graph['gt_omega_default'] = scores[default] if default is not None else None
            graph['gt_omega_median_setting'] = statistics.median(scores.values())
            graph['heldout_graph_setting'] = dict(chosen) if chosen is not None else None
            graph['heldout_mu_setting'] = dict(chosen_mu) if chosen_mu is not None else None
            graph['default_setting'] = dict(default) if default is not None else None
            graph['grid_edges'] = _grid_edges(scores, graph.get('selected_setting') or {})
            # the readings with their cell still a sampled estimate (`gt_omega_sampled_seeds`)
            sampled = graph.get('_sampled', set())
            chosen = {
                'oracle': graph.get('selected_setting'),
                'heldout_graph': graph['heldout_graph_setting'],
                'heldout_mu': graph['heldout_mu_setting'],
                'default': graph['default_setting'],
            }
            graph['sampled_readings'] = sorted(
                [
                    name
                    for name, setting in chosen.items()
                    if setting is not None and tuple(sorted((k, _norm(v)) for k, v in setting.items())) in sampled
                ]
                + (['median_setting'] if sampled else []),
            )
    for row in rows:
        del row['_by_setting']
        row.pop('_sampled', None)
        row.pop('_criterion', None)
    return warnings


def _grid_edges(scores: dict[SettingKey, float], selected: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return each parameter with the selected setting at an end of its grid, and the gain of the last step."""
    edges: dict[str, dict[str, Any]] = {}
    rule = selected.get('k_rule', 'fixed')
    if rule not in ('fixed', 'relative'):
        selected = {name: value for name, value in selected.items() if name != 'k'}
        rule = 'fixed'
    scores = {key: score for key, score in scores.items() if dict(key).get('k_rule', 'fixed') == rule} or scores
    for name, value in selected.items():
        if isinstance(value, bool) or not isinstance(value, float):
            continue
        values = sorted({dict(key)[name] for key in scores})
        if name == 'k' and value == values[0] == MIN_K:
            continue
        if len(values) < 3 or value not in (values[0], values[-1]):  # noqa: PLR2004
            continue
        inward = values[1] if value == values[0] else values[-2]

        def best(at: float, name: str = name) -> float:
            return max(score for key, score in scores.items() if dict(key)[name] == at)

        edges[name] = {
            'edge': 'bottom' if value == values[0] else 'top',
            'value': value,
            'inward': inward,
            'gain': best(value) - best(inward),
        }
    return edges


def _seeded_sweeps(sweep: dict[str, str]) -> dict[str, str]:
    """Return the harness sweep globs of the seeded baselines, derived from the suite's OSLOM glob."""
    stems = sweep['OSLOM'].removeprefix('oslom_')
    return {
        'Leiden': f'pbase_leiden_{stems}',
        'ego-splitting': f'pbase_egosplit_{stems}',
        'CD-DAWN': f'pbase_cddawn_{stems}',
    }


def _planted_k(runs: Path, sweep: dict[str, str]) -> dict[str, float]:
    """Read each graph's planted community count from any sweep that recorded it.

    Arguments:
        runs: the results directory.
        sweep: the suite's method -> run-directory glob mapping.

    Returns:
        Benchmark stem -> planted community count.

    """
    planted: dict[str, float] = {}
    for glob in sweep.values():
        for run_dir in _run_dirs(runs, glob):
            results = run_dir / 'results.csv'
            if not results.exists():
                continue
            rows = list(csv.DictReader(results.open()))
            if rows and rows[0].get('gt_n_communities'):
                planted[rows[0]['graph_label']] = float(rows[0]['gt_n_communities'])
    return planted


def _mu(stem: str) -> float:
    """Recover the mixing parameter from a benchmark stem such as `lfr_mu30_on100_om2`."""
    match = re.search(r'mu(\d+)', stem)
    if match is None:
        msg = f'no mixing parameter in stem {stem!r}'
        raise ValueError(msg)
    return int(match.group(1)) / 100


def main() -> int:
    """Score every method under the matched protocol and write one row per method and graph."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument(
        '--suite',
        choices=sorted(SUITES),
        default='lfr-om2',
        help='the planted family to score. Each writes its own file',
    )
    parser.add_argument('--out', type=Path, default=None, help="default: the suite's own output file under --runs-dir")
    parser.add_argument(
        '--baselines',
        choices=('flat', 'seeded'),
        default='flat',
        help='flat: Leiden, ego-splitting, and CD-DAWN from their one-seed result '
        'files, read by the first-realization tests. Seeded: from their five-seed harness '
        'sweeps, written to a separate file',
    )
    args = parser.parse_args()

    suite = dict(SUITES[args.suite])
    default_out = suite['out']
    if args.baselines == 'seeded' and not suite['flat']:
        parser.error(f'{args.suite} already reads every method from sweeps')
    if args.baselines == 'seeded':
        suite['sweep'] = {**suite['sweep'], **_seeded_sweeps(suite['sweep'])}
        suite['flat'] = {}
        default_out = default_out.replace('.json', '_seeded.json')
    out = args.out if args.out is not None else args.runs_dir / default_out

    print(f'suite: {args.suite} -- {suite["description"]} (baselines: {args.baselines})')
    print('matched protocol: mean over seeds, then max over settings\n')
    rows = _read_flat(args.runs_dir, suite['flat']) + _read_sweeps(args.runs_dir, suite['sweep'])
    # planted `k` is a property of the graph
    planted = _planted_k(args.runs_dir, suite['sweep'])
    for row in rows:
        row['planted_k'] = planted.get(row['stem'])
        row['realisation'] = _realisation(row['stem'])
    if not rows:
        msg = f'no {args.suite} results found under {args.runs_dir}'
        raise SystemExit(msg)

    for warning in add_protocols(rows):
        print(f'  warning: {warning}')

    graphs = {row['stem'] for row in rows}
    methods = sorted({row['method'] for row in rows})
    incomplete = [m for m in methods if len({r['stem'] for r in rows if r['method'] == m}) != len(graphs)]
    if incomplete:
        print(f'\n.   not scored on every graph: {", ".join(incomplete)}')

    payload = {
        'suite': args.suite,
        'suite_description': suite['description'],
        'protocol': 'mean over seeds, then max over settings',
        'unmatched_protocol': 'max over every single run, seeds and settings pooled',
        'protocols': PROTOCOLS,
        'baselines': args.baselines,
        'metric': 'gt_omega',
        'n_graphs': len(graphs),
        'methods': methods,
        'rows': sorted(rows, key=lambda r: (r['method'], r['mu'], r['planted_overlap'])),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + '\n')

    print(f'\nmean gt_Omega over all {len(graphs)} graphs (matched, then unmatched):')
    for method in methods:
        mine = [r for r in rows if r['method'] == method]
        matched = sum(r['gt_omega'] for r in mine) / len(mine)
        lottery = sum(r['gt_omega_lottery'] for r in mine) / len(mine)
        draws = sum(r['runs'] for r in mine) / len(mine)
        print(
            f'  {method:<14} {matched:.4f}   {lottery:.4f}  (+{lottery - matched:.4f} from {draws:.0f} draws per graph)',
        )
    print(
        '\nmean gt_Omega under each selection protocol (oracle, held-out graph, held-out mu, default, median setting):',
    )
    for method in methods:
        mine = [r for r in rows if r['method'] == method]
        cells = []
        for field in PROTOCOLS:
            values = [r[field] for r in mine if r[field] is not None]
            cells.append(f'{sum(values) / len(values):.4f}' if values else '   n/a')
        print(f'  {method:<14} ' + '  '.join(cells))
    print(f'\nWrote {len(rows)} rows to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
