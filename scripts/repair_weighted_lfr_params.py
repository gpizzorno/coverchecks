#!/usr/bin/env python3
"""Correct the recorded weight parameters of the stored weighted suite.

python scripts/repair_weighted_lfr_params.py --dry-run
python scripts/repair_weighted_lfr_params.py

"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

from coverchecks.benchmarks.lfr import _DEFAULT_WEIGHT_MU, load_lfr

SUITE = Path('data/lfr-benchmarks')
PATTERN = 'wlfr_*.json.gz'
INDEX = 'windex.json'

# the distance the weight_mu implied by a file's measured contrast may sit from the default
IMPLIED_TOLERANCE = 0.03

# the fields added or corrected by the repair
WEIGHT_FIELDS = ('weight_mu', 'realised_weight_mu', 'weight_contrast')


def _read(path: Path) -> dict[str, Any]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def _write(path: Path, payload: dict[str, Any]) -> None:
    """Write gzipped JSON deterministically (no timestamp), via a temporary file."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as handle:
        handle.write(json.dumps(payload).encode('utf-8'))
    tmp.replace(path)


def repair(path: Path, *, dry_run: bool) -> dict[str, Any]:
    """Correct one file's weight record, and return what it now says.

    Raises:
        ValueError: if the file's edges imply a weight_mu other than the default, if its stored
            statistics disagree with its own graph, or if the rewrite would alter an edge or the
            planted cover.

    """
    payload = _read(path)
    described = load_lfr(path).describe()

    contrast = described['weight_contrast']
    implied = 1.0 / (1.0 + contrast)
    if abs(implied - _DEFAULT_WEIGHT_MU) > IMPLIED_TOLERANCE:
        msg = (
            f'{path.name}: contrast {contrast:.3f} implies weight_mu {implied:.3f}, not the '
            f'default {_DEFAULT_WEIGHT_MU}. Refusing to record the default'
        )
        raise ValueError(msg)

    stale = {
        key: (payload['stats'].get(key), value)
        for key, value in described.items()
        if key in payload['stats'] and payload['stats'][key] != value
    }
    if stale:
        msg = f'{path.name}: stored stats disagree with the graph: {stale}'
        raise ValueError(msg)

    repaired = dict(payload)
    repaired['params'] = {**payload['params'], 'weight_mu': _DEFAULT_WEIGHT_MU}
    repaired['stats'] = described

    if not dry_run:
        edges, cover = payload['edges'], payload['ground_truth']
        _write(path, repaired)
        after = _read(path)
        if after['edges'] != edges or after['ground_truth'] != cover:
            msg = f'{path.name}: the rewrite altered the graph or its planted cover'
            raise ValueError(msg)

    return {
        'stem': path.name.removesuffix('.json.gz'),
        'recorded_before': payload['params'].get('weight_mu'),
        'weight_mu': _DEFAULT_WEIGHT_MU,
        'implied_weight_mu': round(implied, 4),
        'realised_mu': described['realised_mu'],
        'realised_weight_mu': described['realised_weight_mu'],
        'weight_contrast': contrast,
    }


def repair_index(index: Path, rows: list[dict[str, Any]], *, dry_run: bool) -> None:
    """Add the three weight fields to every row of the suite index."""
    by_stem = {row['stem']: row for row in rows}
    entries = json.loads(index.read_text())
    missing = [entry['stem'] for entry in entries if entry['stem'] not in by_stem]
    if missing:
        msg = f'{index.name} lists graphs that were not repaired: {missing}'
        raise ValueError(msg)
    for entry in entries:
        entry.update({field: by_stem[entry['stem']][field] for field in WEIGHT_FIELDS})
    if not dry_run:
        index.write_text(json.dumps(entries, indent=2, default=str))


def main() -> int:
    """Repair every stored weighted graph and the suite index, or report the changes that would be made."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--suite', type=Path, default=SUITE)
    parser.add_argument('--dry-run', action='store_true', help='report, write nothing')
    args = parser.parse_args()

    paths = sorted(args.suite.glob(PATTERN))
    if not paths:
        print(f'no {PATTERN} under {args.suite}', file=sys.stderr)
        return 1

    rows = [repair(path, dry_run=args.dry_run) for path in paths]
    repair_index(args.suite / INDEX, rows, dry_run=args.dry_run)

    print(f'{"stem":24}{"was":>6}{"now":>6}{"implied":>9}{"mu_real":>9}{"w_share":>9}{"contrast":>10}')
    for row in rows:
        print(
            f'{row["stem"]:24}{row["recorded_before"]:6.2f}{row["weight_mu"]:6.2f}'
            f'{row["implied_weight_mu"]:9.3f}{row["realised_mu"]:9.3f}'
            f'{row["realised_weight_mu"]:9.3f}{row["weight_contrast"]:10.3f}'
        )
    verb = 'would repair' if args.dry_run else 'repaired'
    print(f'\n{verb} {len(rows)} graphs and {INDEX}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
