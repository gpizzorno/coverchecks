#!/usr/bin/env python3
"""Collect stability, overlapping modularity, and accuracy for every setting of every planted sweep into one file.

python scripts/analyse_stability_accuracy.py                     # lfr-om2
python scripts/analyse_stability_accuracy.py --suite lfr-om3
python scripts/analyse_stability_accuracy.py --suite sbm
python scripts/analyse_stability_accuracy.py --suite lfr-om2-replicated

"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import statistics
from pathlib import Path
from typing import Any

from coverchecks.cover_store import find_cover, has_covers, prefetch
from coverchecks.datasets import load_ground_truth
from coverchecks.diagnostics import DEBRIS_SIZE, GIANT_SHARE, SIZE_FLOOR, resolution
from coverchecks.metrics.covers import nodes_to_comms_dict

# results.csv column -> the name it is written under. Seed means throughout
COLUMNS: dict[str, str] = {
    'gt_omega_mean': 'accuracy',
    'gt_onmi_mean': 'accuracy_onmi',
    'gt_f1_mean': 'accuracy_f1',
    'omega_mean': 'stability',
    'ov_modularity_mean': 'q_ov',
    'dq_modularity_mean': 'q_d',
    'lq_modularity_mean': 'q_lr',
    'detected_n_communities': 'k',
    'detected_overlap_pct': 'overlap_pct',
}
# seed agreements computed by a sweep only when its config asks (`coverchecks.scoring.STABILITY_METRICS`)
OPTIONAL_COLUMNS: dict[str, str] = {
    'onmi_mean': 'stability_onmi',
    'onmi_max_mean': 'stability_onmi_max',
    'ari_mean': 'stability_ari',
}


def _compare_methods() -> Any:
    """Load the comparison script, for its suite definitions."""
    spec = importlib.util.spec_from_file_location('compare_methods', Path(__file__).parent / 'compare_methods.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arm_label(raw: str | None) -> str:
    """Name a weight arm: `none` for the control, else its WERW parameters joined.

    `{'werw': 'reinforced', 'werw_traversal': 'both', 'werw_kappa': 20, 'werw_source': 'degree'}`
    becomes `reinforced/both/k20/degree`.
    """
    if not raw:
        return 'none'
    arm = ast.literal_eval(raw)
    if arm.get('werw', 'none') == 'none':
        return 'none'
    return '/'.join(
        [arm['werw'], arm.get('werw_traversal', ''), f'k{arm.get("werw_kappa", "")}', arm.get('werw_source', '')],
    )


def cover_shape(covers: list[dict[str, list[Any]]], n_nodes: int | None = None) -> dict[str, float]:
    """Return the mean over seeds of the shape quantities, and of the resolution measures where `n_nodes` is known."""
    per_seed = []
    for cover in covers:
        sizes: dict[Any, int] = {}
        for communities in cover.values():
            for community in communities:
                sizes[community] = sizes.get(community, 0) + 1
        values = list(sizes.values())
        per_seed.append(
            {
                'debris_pct': 100.0 * sum(1 for s in values if s <= DEBRIS_SIZE) / len(values) if values else 0.0,
                'k_above_floor': float(sum(1 for s in values if s >= SIZE_FLOOR)),
                'placed': float(sum(1 for communities in cover.values() if communities)),
                'largest': float(max(values, default=0)),
                **(resolution(nodes_to_comms_dict({n: c for n, c in cover.items() if c}), n_nodes) if n_nodes else {}),
            },
        )
    return {key: statistics.fmean(seed[key] for seed in per_seed) for key in per_seed[0]} if per_seed else {}


# the shape columns recorded by the harness per setting
RECORDED_SHAPE = {'debris_pct': 'shape_debris_pct_mean', 'k_above_floor': 'shape_k_above_floor_mean'}


def _recorded_shape(row: dict[str, str]) -> dict[str, float]:
    """Return the shape quantities recorded by the sweep itself, or none where it did not record them.

    Only the two computed by the harness: `placed`, `largest`, and the resolution measures need the covers.
    """
    if not all(row.get(column) for column in RECORDED_SHAPE.values()):
        return {}
    return {name: float(row[column]) for name, column in RECORDED_SHAPE.items()}


def sweep_rows(run_dir: Path, method: str, cm: Any, n_nodes: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """Return one row per setting and weight arm of one sweep directory."""
    results = run_dir / 'results.csv'
    if not results.exists():
        return []
    rows = list(csv.DictReader(results.open()))
    if not rows:
        return []
    names = cm._setting_names(json.loads((run_dir / 'manifest.json').read_text())['grid'])  # noqa: SLF001
    stem = rows[0]['graph_label']
    out = []
    for row in rows:
        cover_path = find_cover(run_dir, row['combination_id'])
        shape = (
            cover_shape(json.loads(cover_path.read_text()), (n_nodes or {}).get(stem))
            if cover_path is not None
            else _recorded_shape(row)
        )
        out.append(
            {
                'method': method,
                'stem': stem,
                'mu': cm._mu(stem),  # noqa: SLF001
                'planted_overlap': float(row[cm.OVERLAP_FIELD]),
                'realisation': cm._realisation(stem),  # noqa: SLF001
                'arm': arm_label(row.get('werw_arm')),
                'setting': dict(cm._key(row, names)),  # noqa: SLF001
                'n_seeds': int(row['n_seeds']),
                **{name: float(row[column]) for column, name in COLUMNS.items()},
                **{name: float(row[column]) for column, name in OPTIONAL_COLUMNS.items() if row.get(column)},
                **shape,
            },
        )
    return out


def collect(
    runs: Path,
    sweep: dict[str, str | list[str]],
    cm: Any,
    n_nodes: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Return every row of every sweep of a suite, the seeded baselines included where they exist."""
    rows = []
    for method, globs in sweep.items():
        found = 0
        run_dirs = list(cm._run_dirs(runs, globs))  # noqa: SLF001
        prefetch(d for d in run_dirs if has_covers(d))  # where the covers are absent, use the recorded shape
        for run_dir in run_dirs:
            new = sweep_rows(run_dir, method, cm, n_nodes)
            rows += new
            found += bool(new)
        print(f'  {method:<14} {found:>4} graphs', flush=True)
    return rows


def main() -> int:
    """Collect one suite and write it beside its method comparison."""
    cm = _compare_methods()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    parser.add_argument('--suite', choices=sorted(cm.SUITES), default='lfr-om2')
    parser.add_argument('--data-dir', default='data', help="for the planted covers' own resolution")
    parser.add_argument(
        '--out',
        type=Path,
        default=None,
        help="default: runs/stability_accuracy<suffix>.json, the suffix carried by the suite's method comparison",
    )
    args = parser.parse_args()

    suite = cm.SUITES[args.suite]
    sweep = dict(suite['sweep'])
    if suite['flat']:
        # the base suites read their baselines from one-seed files
        sweep.update(cm._seeded_sweeps(sweep))  # noqa: SLF001
    out = args.out or args.runs_dir / suite['out'].replace('method_comparison', 'stability_accuracy')

    print(f'suite: {args.suite} -- {suite["description"]}')
    planted = {row['stem']: row for row in json.loads((args.runs_dir / 'planted_graphs.json').read_text())}
    rows = collect(args.runs_dir, sweep, cm, {stem: int(row['n_nodes']) for stem, row in planted.items()})
    if not rows:
        msg = f'no {args.suite} sweeps found under {args.runs_dir}'
        raise SystemExit(msg)
    # the planted cover's own resolution
    truth = {}
    for stem in sorted({row['stem'] for row in rows}):
        cover = load_ground_truth(planted[stem]['dataset'], args.data_dir)
        assert cover is not None
        truth[stem] = resolution(cover, int(planted[stem]['n_nodes']))
    payload = {
        'suite': args.suite,
        'suite_description': suite['description'],
        'fields': {
            **{name: f'{column} of the sweep (a mean over seeds)' for column, name in COLUMNS.items()},
            **{name: f'{column} of the sweep, where it was computed' for column, name in OPTIONAL_COLUMNS.items()},
            'debris_pct': f'share of communities with at most {DEBRIS_SIZE} members, mean over seeds',
            'k_above_floor': f'communities with at least {SIZE_FLOOR} members, mean over seeds',
            'placed': 'nodes in at least one community, mean over seeds',
            'largest': 'largest community, mean over seeds',
            'arm': "weight configuration: 'none' is the control; the others are WERW-Kpath weightings computed before "
            'detection',
            'mu': 'requested mixing parameter, parsed from the stem',
            'substantive_per_kn': (
                f'communities above the size floor ({SIZE_FLOOR} members) per 1,000 nodes, mean over seeds'
            ),
            'resolved_fraction': (
                f'share of nodes in a community of {SIZE_FLOOR} members to {GIANT_SHARE} of the graph, mean over seeds'
            ),
            'effective_resolution_per_kn': (
                'the effective community count per 1,000 nodes: the exponential of the '
                'entropy of memberships over those communities and one unresolved class, '
                'mean over seeds'
            ),
        },
        'truth': truth,
        'methods': sorted({row['method'] for row in rows}),
        'n_graphs': len({row['stem'] for row in rows}),
        'rows': sorted(
            rows,
            key=lambda r: (
                r['method'],
                r['mu'],
                r['planted_overlap'],
                r['stem'],
                r['arm'],
                sorted(r['setting'].items()),
            ),
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=None, separators=(',', ':')) + '\n')
    print(f'Wrote {len(rows)} rows ({payload["n_graphs"]} graphs) to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
