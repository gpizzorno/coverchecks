"""Module for finding a sweep's covers in its directory or in the deposit's archives."""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import IO, cast

DEPOSIT_ENV = 'COVERCHECKS_DEPOSIT'
# set to 1 to ignore the loose copies and read every cover from the archives
FROM_DEPOSIT_ENV = 'COVERCHECKS_COVERS_FROM_DEPOSIT'
# extraction folder, used by worker processes to find prefetched covers
CACHE_ENV = 'COVERCHECKS_COVER_CACHE'
COVERS = 'covers'
# written into a sweep's extracted folder when all covers are extracted
_COMPLETE = '.complete'

# run directories already extracted, and the target folder
_FETCHED: set[str] = set()
_CACHE: list[Path] = []


class MissingCoversError(FileNotFoundError):
    """A sweep's covers are neither in its run directory nor in any archive of the deposit."""


def deposit_root() -> Path:
    """Return the deposit folder: `COVERCHECKS_DEPOSIT`, or `~/Deposits/coverchecks`."""
    return Path(os.environ.get(DEPOSIT_ENV) or Path.home() / 'Deposits' / 'coverchecks')


def _from_deposit_only() -> bool:
    return os.environ.get(FROM_DEPOSIT_ENV, '') not in ('', '0')


@cache
def archive_index(root: Path) -> dict[str, Path]:
    """Map each run directory named in a covers list under `root` to its archive.

    A list pairs with the `.tar.zst` of the same name. Without one, a list is passed over.

    Raises:
        ValueError: if two archives claim one run directory.

    """
    index: dict[str, Path] = {}
    if not root.is_dir():
        return index
    for listing in sorted(root.rglob('*.list')):
        archive = listing.with_suffix('.tar.zst')
        for line in listing.read_text().splitlines():
            if not line.endswith(f'/{COVERS}'):
                continue
            name = line.removesuffix(f'/{COVERS}')
            if index.setdefault(name, archive) != archive:
                msg = f'{name} is in two archives: {index[name].name} and {archive.name}'
                raise ValueError(msg)
    return index


def _cache_root() -> Path:
    if not _CACHE:
        inherited = os.environ.get(CACHE_ENV)
        if inherited and Path(inherited).is_dir():
            _CACHE.append(Path(inherited))
        else:
            folder = Path(tempfile.mkdtemp(prefix='coverchecks_covers_'))
            atexit.register(shutil.rmtree, folder, ignore_errors=True)
            os.environ[CACHE_ENV] = str(folder)
            _CACHE.append(folder)
    return _CACHE[0]


def _extracted(name: str) -> bool:
    return name in _FETCHED or (
        bool(_CACHE or os.environ.get(CACHE_ENV)) and (_cache_root() / name / _COMPLETE).is_file()
    )


def _loose(run_dir: Path) -> Path | None:
    folder = run_dir / COVERS
    return folder if folder.is_dir() and not _from_deposit_only() else None


def prefetch(run_dirs: Iterable[Path | str]) -> None:
    """Make every listed sweep's covers readable, extracting those without loose copies in one pass per archive.

    Raises:
        MissingCoversError: if a sweep has no loose covers and no archive includes it, or its archive holds none.

    """
    wanted = {
        Path(run_dir).name
        for run_dir in run_dirs
        if _loose(Path(run_dir)) is None and not _extracted(Path(run_dir).name)
    }
    if not wanted:
        return
    root = deposit_root()
    index = archive_index(root)
    absent = sorted(name for name in wanted if name not in index)
    if absent:
        msg = (
            f'{len(absent)} sweeps have no loose covers and are in no archive under {root} '
            f'(first: {absent[0]}). Set {DEPOSIT_ENV} or pull them'
        )
        raise MissingCoversError(msg)
    by_archive: dict[Path, set[str]] = defaultdict(set)
    for name in wanted:
        by_archive[index[name]].add(name)
    for archive, names in sorted(by_archive.items()):
        _extract(archive, names, _cache_root())


def _extract(archive: Path, names: set[str], cache_root: Path) -> None:
    """Copy the named sweeps' covers out of one archive in a single pass, and mark each sweep complete."""
    print(f'cover_store: extracting {len(names):,} sweeps from {archive.name}', file=sys.stderr, flush=True)
    found: set[str] = set()
    # zstd skips a symbolic link, so it is given the file the link points to
    with subprocess.Popen(['zstd', '-dcq', str(archive.resolve())], stdout=subprocess.PIPE) as proc:
        # opened before the `with`, so that an unreadable stream is reported as zstd's failure
        try:
            tar = tarfile.open(fileobj=proc.stdout, mode='r|')  # noqa: SIM115
        except tarfile.ReadError as error:
            msg = f'zstd failed reading {archive}'
            raise OSError(msg) from error
        with tar:
            for info in tar:
                parts = info.name.split('/')
                if not info.isfile() or parts[0] not in names:
                    continue
                if len(parts) != 3 or parts[1] != COVERS or parts[2] in ('', '.', '..'):  # noqa: PLR2004
                    msg = f'{archive.name}: unexpected member {info.name}'
                    raise ValueError(msg)
                target = cache_root / info.name
                target.parent.mkdir(parents=True, exist_ok=True)
                # written beside the target and renamed
                partial = target.with_name(f'{target.name}.{os.getpid()}.partial')
                with cast('IO[bytes]', tar.extractfile(info)) as source, partial.open('wb') as sink:
                    shutil.copyfileobj(source, sink)
                partial.replace(target)
                found.add(parts[0])
    if proc.returncode:
        msg = f'zstd failed reading {archive}'
        raise OSError(msg)
    if names - found:
        msg = f'{archive.name} holds no covers for {sorted(names - found)[0]}, though its list includes it'
        raise MissingCoversError(msg)
    for name in found:
        (cache_root / name / _COMPLETE).touch()
    _FETCHED.update(found)


def covers_dir(run_dir: Path | str) -> Path:
    """Return the folder holding a sweep's covers, its own `covers/` or the extracted copy."""
    run_dir = Path(run_dir)
    loose = _loose(run_dir)
    if loose is not None:
        return loose
    prefetch([run_dir])
    return _cache_root() / run_dir.name / COVERS


def cover_file(run_dir: Path | str, combination_id: str) -> Path:
    """Return the path of one combination's covers (the file written by the harness as `covers/<combination_id>.json`).

    Raises:
        MissingCoversError: if the sweep's covers are nowhere, or hold no file for the combination.

    """
    path = covers_dir(run_dir) / f'{combination_id}.json'
    if not path.is_file():
        msg = f'{Path(run_dir).name}: no cover file for combination {combination_id}'
        raise MissingCoversError(msg)
    return path


def find_cover(run_dir: Path | str, combination_id: str) -> Path | None:
    """Return one combination's covers, or None if the sweep kept none, loose or archived."""
    if not has_covers(run_dir):
        return None
    path = covers_dir(run_dir) / f'{combination_id}.json'
    return path if path.is_file() else None


def has_covers(run_dir: Path | str) -> bool:
    """Report whether a sweep's covers can be read, loose or from an archive, without extracting anything."""
    run_dir = Path(run_dir)
    return _loose(run_dir) is not None or run_dir.name in archive_index(deposit_root())
