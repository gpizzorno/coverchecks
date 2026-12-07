#!/usr/bin/env python3
"""Copy new fields from a diagnostic re-run into the recorded results.

python scripts/merge_diagnostic_fields.py --from runs/enron_diagnostics_dwo.json \
        --into runs/enron_diagnostics.json --fields dwo_modularity dwo_modularity_w covers_dir

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# fields allowed to differ without blocking a merge
IGNORED = ('seconds_per_seed', 'fields_source')

# the fields making a row unique, matching `coverchecks.diagnostics.identity`
KEY = ('graph', 'arm', 'method', 'threshold')


def _key(row: dict[str, Any]) -> tuple:
    """Return the identity of one result row."""
    return tuple(row[field] for field in KEY)


def moved_fields(recorded: dict[str, Any], rerun: dict[str, Any], adding: tuple[str, ...]) -> list[str]:
    """Return the shared fields with differing values.

    Arguments:
        recorded: the row on disk.
        rerun: the matching row from the re-run.
        adding: the fields being merged, which are expected to be new.

    Returns:
        The names of the fields that moved, sorted. Empty when the arm reproduced.

    """
    shared = (set(recorded) & set(rerun)) - set(IGNORED) - set(adding)
    return sorted(field for field in shared if recorded[field] != rerun[field])


def merge_one(
    recorded: dict[str, Any],
    rerun: dict[str, Any] | None,
    fields: tuple[str, ...],
    source: Path,
) -> tuple[int, str]:
    """Copy the named fields into one arm if, and only if, nothing else about the arm moved.

    Arguments:
        recorded: the recorded row, modified in place when the fields are copied.
        rerun: the matching row from the re-run, or None if it has none.
        fields: the fields to copy.
        source: the re-run's path, recorded as provenance.

    Returns:
        `(0, note)` skipped, `(1, note)` refused, `(2, name)` merged.

    """
    name = f'{recorded["method"]}:{recorded["arm"]}'
    if rerun is None:
        return (0, f'{name} (absent from {source})')
    missing = [f for f in fields if f not in rerun]
    if missing:
        return (0, f'{name} (the re-run carries no {", ".join(missing)})')
    moved = moved_fields(recorded, rerun, fields)
    if moved:
        return (1, f'{name}—moved: {", ".join(moved)}')
    clash = [f for f in fields if f in recorded and recorded[f] != rerun[f]]
    if clash:
        return (1, f'{name}—already recorded with a different value: {", ".join(clash)}')
    for field in fields:
        recorded[field] = rerun[field]
    recorded['fields_source'] = (
        f'{", ".join(fields)} from {source.name}; every other field of this configuration is identical, '
        'so they describe the cover recorded here'
    )
    return (2, name)


def main() -> int:
    """Merge where the arms agree, refuse where they do not, and report both."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--from', dest='source', type=Path, required=True, help='the re-run')
    parser.add_argument(
        '--into', dest='target', type=Path, required=True, help='the recorded results to add the fields to'
    )
    parser.add_argument('--fields', nargs='+', required=True, help='the fields to copy')
    parser.add_argument('--dry-run', action='store_true', help='report without writing')
    args = parser.parse_args()

    fields = tuple(args.fields)
    rerun = {_key(row): row for row in json.loads(args.source.read_text())}
    target = json.loads(args.target.read_text())

    outcomes: tuple[list[str], list[str], list[str]] = ([], [], [])
    for row in target:
        verdict, note = merge_one(row, rerun.get(_key(row)), fields, args.source)
        outcomes[verdict].append(note)
    skipped, refused, merged = outcomes

    for note in merged:
        print(f'  merged   {note}')
    for note in refused:
        print(f'  refused  {note}')
    for note in skipped:
        print(f'  skipped  {note}')

    if not args.dry_run and merged:
        args.target.write_text(json.dumps(target, indent=1))
        print(f'\nWrote {len(merged)} arm(s) to {args.target}')
    elif args.dry_run:
        print('\ndry run, nothing written')

    # non-zero when an arm was refused
    return 1 if refused else 0


if __name__ == '__main__':
    raise SystemExit(main())
