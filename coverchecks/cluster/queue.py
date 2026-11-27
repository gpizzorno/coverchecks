"""Module for managing plan lists and unit queues."""

from __future__ import annotations

import glob
import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from research_helpers.sweep import PARTS_DIR

from coverchecks.cluster.collect import missing_task_indices
from coverchecks.cluster.grid import MANIFEST_NAME, Manifest, slice_bounds
from coverchecks.cluster.runner import COVERS_DIR

# recommended ceiling on elements per array
MAX_ARRAY = 1000
QUEUE_SUFFIX = '.units'


@dataclass(frozen=True)
class Unit:
    """A slice of a sweep, as a single `coverchecks.cluster run --task` call runs it."""

    run_dir: str
    task: int

    def line(self) -> str:
        """Render the unit as a queue-file line."""
        return f'{self.run_dir}\t{self.task}'


def read_plan_list(path: Path) -> list[tuple[Path, Path]]:
    """Read a plan list of one `config<TAB>run_dir` per line, skipping blank lines and comments.

    Raises:
        ValueError: if a line does not have exactly two fields.

    """
    pairs = []
    for number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        fields = line.split('\t')
        if len(fields) != 2:  # noqa: PLR2004
            msg = f'{path}:{number}: expected "config<TAB>run_dir", got {raw!r}'
            raise ValueError(msg)
        pairs.append((Path(fields[0]), Path(fields[1])))
    return pairs


def expand_run_dirs(patterns: Iterable[str]) -> list[Path]:
    """Expand run-directory arguments, taking glob patterns and plain paths.

    Only directories holding a manifest are kept, and the result is sorted without duplicates.

    Raises:
        FileNotFoundError: if a plain path is not a planned run directory, or a pattern matches none.

    """
    found: set[Path] = set()
    for pattern in patterns:
        if glob.has_magic(pattern):
            # glob.glob, not Path.glob because it refuses an absolute pattern
            matches = [
                Path(m)
                for m in glob.glob(pattern)  # noqa: PTH207
                if (Path(m) / MANIFEST_NAME).exists()
            ]
            if not matches:
                msg = f'{pattern!r} matches no planned run directory'
                raise FileNotFoundError(msg)
            found.update(matches)
        else:
            path = Path(pattern)
            if not (path / MANIFEST_NAME).exists():
                msg = f'{path} is not a planned run directory (no {MANIFEST_NAME}), run plan first'
                raise FileNotFoundError(msg)
            found.add(path)
    return sorted(found)


def by_method(run_dirs: Iterable[Path], include: set[str] | None = None, exclude: set[str] | None = None) -> list[Path]:
    """Keep the sweeps with manifests naming a method in `include` and none in `exclude`."""
    kept = []
    for run_dir in run_dirs:
        method = Manifest.load(run_dir).method
        if (include is None or method in include) and method not in (exclude or set()):
            kept.append(run_dir)
    return kept


# how often `build_units(pending=True)` reports progress
# in sweeps
PENDING_PROGRESS = 250


def build_units(run_dirs: Iterable[Path], *, pending: bool = False) -> list[Unit]:
    """Return every slice of every sweep, in run-directory then task order."""
    run_dirs = list(run_dirs)
    units = []
    for number, run_dir in enumerate(run_dirs, start=1):
        tasks = missing_task_indices(run_dir) if pending else range(1, Manifest.load(run_dir).n_tasks + 1)
        units += [Unit(str(run_dir), task) for task in tasks]
        # `pending` reads every part file (slow on network storage)
        if pending and number % PENDING_PROGRESS == 0:
            print(f'  {number} of {len(run_dirs)} sweeps read', flush=True)
    return units


def shuffled(units: list[Unit], seed: int) -> list[Unit]:
    """Return the units in a seeded random order, so each array element draws a mix of sweeps."""
    order = list(units)
    random.Random(seed).shuffle(order)
    return order


def chunk(units: list[Unit], per_task: int, max_array: int = MAX_ARRAY) -> list[list[Unit]]:
    """Split units into queue files, each small enough for one array of at most `max_array`.

    Raises:
        ValueError: if `per_task` or `max_array` is below 1.

    """
    if per_task < 1 or max_array < 1:
        msg = f'per_task and max_array must be at least 1, got {per_task} and {max_array}'
        raise ValueError(msg)
    size = per_task * max_array
    return [units[i : i + size] for i in range(0, len(units), size)]


def write_queues(
    units: list[Unit], out: Path, per_task: int, max_array: int = MAX_ARRAY, *, force: bool = False
) -> list[tuple[Path, int]]:
    """Write the queue files for a list of units.

    Files are named `<out>.01.units`, `<out>.02.units`, ...

    An existing queue of the same stem is refused unless `force` is set, which removes every file
    of the old queue first.

    Raises:
        FileExistsError: if a queue of this stem exists and `force` is not set.

    Returns:
        ``(path, n_elements)`` for each file, where `n_elements` is the array width to submit.

    """
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.parent.glob(f'{out.name}.*{QUEUE_SUFFIX}'))
    if existing and not force:
        msg = (
            f'{existing[0]} exists. Give this queue a new --out (e.g. {out.name}_r1); rewrite '
            'it with --force only once no array is still reading it'
        )
        raise FileExistsError(msg)
    for stale in existing:
        stale.unlink()
    written = []
    for number, part in enumerate(chunk(units, per_task, max_array), start=1):
        path = out.parent / f'{out.name}.{number:02d}{QUEUE_SUFFIX}'
        path.write_text(''.join(unit.line() + '\n' for unit in part))
        written.append((path, -(-len(part) // per_task)))
    return written


def read_units(path: Path, element: int, per_task: int) -> list[Unit]:
    """Return the units of a queue run by array element `element` (1-based).

    Raises:
        ValueError: if `element` or `per_task` is below 1, or a line is malformed.

    """
    if element < 1 or per_task < 1:
        msg = f'element and per_task must be at least 1, got {element} and {per_task}'
        raise ValueError(msg)
    lines = path.read_text().splitlines()
    block = lines[(element - 1) * per_task : element * per_task]
    units = []
    for raw in block:
        fields = raw.split('\t')
        if len(fields) != 2:  # noqa: PLR2004
            msg = f'{path}: malformed unit {raw!r}'
            raise ValueError(msg)
        units.append(Unit(fields[0], int(fields[1])))
    return units


# appended to a set-aside part file or cover
QUARANTINE_SUFFIX = '.quarantined'


def _damaged(part: Path) -> bool:
    """Return whether a part file holds NUL bytes or a line that is not a JSON object."""
    data = part.read_bytes()
    if b'\x00' in data:
        return True
    for line in data.decode('utf-8', errors='replace').splitlines():
        if not line.strip():
            continue
        try:
            json.loads(line)
        except json.JSONDecodeError:
            return True
    return False


def _set_aside(path: Path) -> None:
    target = path.with_name(path.name + QUARANTINE_SUFFIX)
    number = 1
    while target.exists():
        number += 1
        target = path.with_name(f'{path.name}{QUARANTINE_SUFFIX}.{number}')
    path.rename(target)


def quarantine(units: Iterable[Unit], *, apply: bool = False) -> Counter[str]:
    """Set aside every result of these units, so that `queue --pending` runs them again.

    For units that two processes ran at once.

    Arguments:
        units: the units the duplicated elements ran (`read_units` of each element).
        apply: rename the files, or only count them without it.

    Returns:
        Counts of the units, part files, damaged part files, and covers found, and of the files set aside.

    """
    counts: Counter[str] = Counter()
    for unit in units:
        run_dir = Path(unit.run_dir)
        manifest = Manifest.load(run_dir)
        start, end = slice_bounds(manifest.n_combinations, manifest.n_tasks, unit.task)
        part = run_dir / PARTS_DIR / f'task-{unit.task:05d}.jsonl'
        covers = [run_dir / COVERS_DIR / f'{c["combination_id"]}.json' for c in manifest.combinations[start:end]]
        counts['units'] += 1
        if part.exists():
            counts['part files'] += 1
            counts['damaged part files'] += _damaged(part)
        found = [c for c in covers if c.exists()]
        counts['covers'] += len(found)
        if apply:
            for path in ([part] if part.exists() else []) + found:
                _set_aside(path)
                counts['set aside'] += 1
    return counts
