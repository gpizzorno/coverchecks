#!/usr/bin/env python3
"""Emit OSLOM's sweep configs for the cluster, for the LFR grid and the wiki-topcats subsamples.

python scripts/make_oslom_configs.py

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONFIG_DIR = Path('configs/oslom')

# OSLOM's own defaults are t=0.1, cp=0.5. t is nearly inert (0.05/0.1/0.2 within 2% of each
# other in mean gt_Omega), so it is kept narrow; cp is the axis this sweep explores
THRESHOLDS = [0.05, 0.1, 0.2]
COVERAGES = [0.1, 0.3, 0.5, 0.7, 0.9]

# WERW arms
WERW_ARMS: list[dict[str, object]] = [
    {'werw': 'none'},
    {'werw': 'reinforced', 'werw_traversal': 'both', 'werw_kappa': 20, 'werw_source': 'degree'},
    {'werw': 'uniform', 'werw_traversal': 'both', 'werw_kappa': 20, 'werw_source': 'degree'},
    {'werw': 'reinforced', 'werw_traversal': 'out', 'werw_kappa': 20, 'werw_source': 'degree'},
    {'werw': 'reinforced', 'werw_traversal': 'both', 'werw_kappa': 5, 'werw_source': 'degree'},
    {'werw': 'reinforced', 'werw_traversal': 'both', 'werw_kappa': 20, 'werw_source': 'uniform'},
]


def _yaml_grid(arms: list[dict[str, object]]) -> str:
    """Render the grid block. Arms are emitted as a list of dicts, one combination each."""
    lines = ['grid:', f'  threshold: {json.dumps(THRESHOLDS)}', f'  coverage: {json.dumps(COVERAGES)}', '  werw_arm:']
    lines.extend(f'    - {json.dumps(arm)}' for arm in arms)
    return '\n'.join(lines)


def main() -> int:
    """Write every OSLOM config and report the resulting grid sizes."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--out-dir', default=str(CONFIG_DIR))
    parser.add_argument(
        '--index',
        default='index.json',
        help="suite index to read. build_lfr.py writes '<prefix>index.json', "
        'so a suite built with --prefix needs its own index named here -- '
        'otherwise this silently regenerates configs for whichever suite '
        'wrote index.json last',
    )
    args = parser.parse_args()

    config_dir = Path(args.out_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    suite_dirs = ('lfr-benchmarks', 'sbm-benchmarks')
    found = [
        Path(args.data_dir) / d / args.index for d in suite_dirs if (Path(args.data_dir) / d / args.index).exists()
    ]
    if len(found) > 1:
        listed = ', '.join(str(p) for p in found)
        msg = f'{args.index} is ambiguous -- it exists in more than one suite directory: {listed}'
        raise FileNotFoundError(msg)
    index_path = found[0] if found else None
    if index_path is None:
        available = sorted(f'{d}/{p.name}' for d in suite_dirs for p in (Path(args.data_dir) / d).glob('*index.json'))
        msg = (
            f'{args.index} not found under {" or ".join(suite_dirs)}; build a suite first with '
            f'scripts/build_lfr.py or scripts/build_sbm.py. '
            f'Indexes present: {", ".join(available) or "<none>"}'
        )
        raise FileNotFoundError(msg)
    suite = json.loads(index_path.read_text())
    written = []

    for entry in suite:
        stem = entry['stem']
        # each index entry names its own dataset, so one generator serves both planted families
        dataset = entry.get('dataset', f'lfr:{stem}')
        name = f'oslom_{stem}'
        body = f"""method: oslom
dataset: {dataset}
graph_label: {stem}
n_seeds: 5
random_seed_base: 42
max_tasks: 16
keep_covers: true

{_yaml_grid(WERW_ARMS)}
"""
        (config_dir / f'{name}.yaml').write_text(body)
        written.append((name, len(THRESHOLDS) * len(COVERAGES) * len(WERW_ARMS)))

    for i in range(5):
        label = f'sub{i:02d}'
        name = f'oslom_wt_{label}'
        body = f"""method: oslom
dataset: wikitopcats:{label}
graph_label: {label}
n_seeds: 3
random_seed_base: 42
max_tasks: 32
keep_covers: true

grid:
  threshold: {json.dumps(THRESHOLDS)}
  coverage: {json.dumps(COVERAGES)}
  werw_arm:
    - {json.dumps({'werw': 'none'})}
"""
        (config_dir / f'{name}.yaml').write_text(body)
        written.append((name, len(THRESHOLDS) * len(COVERAGES)))

    lfr_total = sum(n for name, n in written if not name.startswith('oslom_wt_'))
    wt_total = sum(n for name, n in written if name.startswith('oslom_wt_'))
    print(f'Wrote {len(written)} configs to {config_dir}/')
    print(f'  LFR:          {len(suite)} graphs x {written[0][1]} combinations = {lfr_total}')
    print(f'  wiki-topcats: 5 subsamples x {len(THRESHOLDS) * len(COVERAGES)} = {wt_total}')
    print(f'  combinations total: {lfr_total + wt_total}')
    print()
    print('Plan them all with:')
    print(
        f'  for c in {config_dir}/*.yaml; do n=$(basename "$c" .yaml); '
        'python -m coverchecks.cluster plan --config "$c" --run-dir "runs/$n"; done',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
