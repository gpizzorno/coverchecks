#!/usr/bin/env python3
"""Fetch the planted suites from the deposit on Zenodo into `data/`.

    python scripts/fetch_suites.py                   # the three archives, 0.68 GB
    python scripts/fetch_suites.py sbm-benchmarks    # one of them, 16 MB
    python scripts/fetch_suites.py --list            # what each archive holds and how much of it is here
    python scripts/fetch_suites.py --force           # also replace the files that differ from the deposit's

The repository carries the first realization of the 1,000-node suites. The deposit adds the others (`r01_` to
`r09_`) and the 10,000- and 50,000-node suites. Each archive is checked against the deposit's `SHA256SUMS` and
unpacks into its own folder in `data/`, beside the first realization. A file already present is checked and kept,
so a partial pool is completed rather than downloaded again. A file that differs from the deposit's copy is
reported and replaced only under `--force`.

`data/deposit_suites.sha256` records the SHA-256 of every file held by the three archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any

from research_helpers.archive import digest

from coverchecks.datasets import DEPOSIT_DOI

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data' / 'deposit_suites.sha256'
# deposit folders, one archive each
ARCHIVES = ('lfr-benchmarks', 'sbm-benchmarks', 'lfr-large')
CHECKSUMS = 'SHA256SUMS'
API = 'https://zenodo.org/api/records'
# generic client name
USER_AGENT = 'coverchecks-fetch-suites'
TIMEOUT = 60
BLOCK = 1 << 20
# only report progress for files larger than this size
PROGRESS_FROM = 8 << 20
# number of differing files to show before summarizing the rest
SHOWN = 5


@dataclass
class Survey:
    """Contents of one archive compared to the local data."""

    recorded: dict[str, str]
    missing: set[str] = field(default_factory=set)
    differing: set[str] = field(default_factory=set)

    def wanted(self, *, force: bool) -> set[str]:
        """Return the missing members (and the differing ones under `--force`)."""
        return (self.missing | self.differing) if force else set(self.missing)


def read_checksums(text: str) -> dict[str, str]:
    """Return `{name: digest}` from a checksum file."""
    sums = {}
    for line in text.splitlines():
        value, _, name = line.partition('  ')
        if value and name:
            sums[name.strip()] = value.strip()
    return sums


def read_manifest(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Return the recorded digest of every member, grouped by the archive that holds it.

    Arguments:
        path: the record of the deposited suites, by default the repository's `data/deposit_suites.sha256`.

    Returns:
        Archive name, e.g. 'sbm-benchmarks', to `{member: digest}`, members named relative to `data/`.

    """
    grouped: dict[str, dict[str, str]] = {name: {} for name in ARCHIVES}
    for member, value in read_checksums((path or MANIFEST).read_text(encoding='utf-8')).items():
        grouped[PurePosixPath(member).parts[0]][member] = value
    return grouped


def survey(recorded: dict[str, str], data_dir: Path) -> Survey:
    """Hash the members of one archive already in `data_dir`.

    Arguments:
        recorded: the archive's members and their digests.
        data_dir: the folder receiving the unpacked archive.

    Returns:
        The members missing from `data_dir`, and those present with other bytes.

    """
    found = Survey(recorded)
    for member, value in recorded.items():
        path = data_dir / member
        if not path.is_file():
            found.missing.add(member)
        elif digest(path) != value:
            found.differing.add(member)
    return found


def record_id(doi: str) -> str:
    """Return the Zenodo record id at the end of a DOI, a record URL, or a bare id.

    Raises:
        SystemExit: if it ends in no number.

    """
    match = re.search(r'(\d+)/?\s*$', doi)
    if not match:
        msg = f'could not read a Zenodo record id out of {doi!r}'
        raise SystemExit(msg)
    return match.group(1)


def _open(url: str) -> IO[bytes]:
    """Open a URL as a generic client."""
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    try:
        return urllib.request.urlopen(request, timeout=TIMEOUT)
    except urllib.error.HTTPError as error:
        msg = f'{url} returned {error.code}. Check the DOI, and that the record is public'
        raise SystemExit(msg) from error
    except urllib.error.URLError as error:
        msg = f'{url} could not be reached: {error.reason}'
        raise SystemExit(msg) from error


def fetch_record(doi: str, api: str = API) -> dict[str, Any]:
    """Return the record named by a DOI, where a concept DOI resolves to the latest version.

    Arguments:
        doi: DOI, record URL, or record id.
        api: the records endpoint.

    Returns:
        The record's JSON.

    Raises:
        SystemExit: if the record cannot be read or lists no files.

    """
    url = f'{api}/{record_id(doi)}'
    with _open(url) as response:
        record = json.load(response)
    if not record.get('files'):
        msg = f'the record at {url} lists no files'
        raise SystemExit(msg)
    return record


def record_files(record: dict[str, Any]) -> dict[str, tuple[str, int]]:
    """Return each file of a record, as its download link and size."""
    return {
        entry['key']: (entry['links'].get('self') or entry['links']['download'], int(entry.get('size', 0)))
        for entry in record['files']
    }


def _describe(record: dict[str, Any]) -> str:
    """Return a record's id and version."""
    return f'record {record.get("id")} (version {record.get("metadata", {}).get("version", "unknown")})'


def download(url: str, destination: Path, size: int = 0) -> Path:
    """Stream one file to disk, reporting progress for anything large.

    Arguments:
        url: the file's download link.
        destination: the path written to.
        size: its size in bytes, for the progress line and the check.

    Returns:
        The file written.

    Raises:
        SystemExit: if fewer or more bytes arrive than listed in the record.

    """
    written = 0
    progress = size > PROGRESS_FROM and sys.stdout.isatty()
    with _open(url) as response, destination.open('wb') as handle:
        while block := response.read(BLOCK):
            handle.write(block)
            written += len(block)
            if progress:
                print(f'\r  {destination.name:<24} {written / 1e6:7.1f} of {size / 1e6:.1f} MB', end='', flush=True)
    if progress:
        print()
    if size and written != size:
        msg = f'{destination.name}: {written:,} bytes arrived of the {size:,} listed in the record. Run again'
        raise SystemExit(msg)
    return destination


def _member_name(member: tarfile.TarInfo, archive: str, recorded: dict[str, str]) -> str | None:
    """Return a member's name if it is a recorded file, None for a directory, and stop on anything else."""
    name = PurePosixPath(member.name)
    if name.is_absolute() or '..' in name.parts or not name.parts or name.parts[0] != archive:
        msg = f'{archive}.tar.gz holds a member outside {archive}/: {member.name}'
        raise SystemExit(msg)
    if member.isdir():
        return None
    if not member.isfile():
        msg = f'{archive}.tar.gz holds a member that is not a regular file: {member.name}'
        raise SystemExit(msg)
    if str(name) not in recorded:
        msg = (
            f'{MANIFEST.name} does not record {member.name}, held by {archive}.tar.gz. The record may be a '
            'later version of the deposit than the one described by this clone: update the clone, or pass --doi '
            'the version DOI described by this clone'
        )
        raise SystemExit(msg)
    return str(name)


def unpack(archive: Path, name: str, recorded: dict[str, str], wanted: set[str], data_dir: Path) -> int:
    """Unpack the wanted members of one archive, each checked against its recorded digest.

    Arguments:
        archive: the downloaded `.tar.gz`.
        name: its folder, e.g. 'sbm-benchmarks'.
        recorded: every member it should hold, with its digest.
        wanted: the members to place.
        data_dir: the folder it unpacks into.

    Returns:
        The number of files placed.

    Raises:
        SystemExit: if a member lies outside its folder, is not a regular file, is not recorded, or has other
            bytes than recorded, or if a recorded member is absent.

    """
    seen = set()
    with tempfile.TemporaryDirectory(dir=data_dir, prefix='.fetch-') as tmp, tarfile.open(archive, 'r:gz') as tar:
        staging = Path(tmp)
        for member in tar:
            member_name = _member_name(member, name, recorded)
            if member_name is None:
                continue
            seen.add(member_name)
            if member_name not in wanted:
                continue
            source = tar.extractfile(member)
            if source is None:
                msg = f'{archive.name}: {member.name} could not be read'
                raise SystemExit(msg)
            target = staging / member_name
            target.parent.mkdir(parents=True, exist_ok=True)
            hasher = hashlib.sha256()
            with source, target.open('wb') as handle:
                while block := source.read(BLOCK):
                    hasher.update(block)
                    handle.write(block)
            if hasher.hexdigest() != recorded[member_name]:
                msg = f'{member.name} has other bytes than recorded in {MANIFEST.name}'
                raise SystemExit(msg)
        absent = sorted(set(recorded) - seen)
        if absent:
            msg = f'{archive.name} lacks {len(absent):,} of the files recorded in {MANIFEST.name}, first {absent[0]}'
            raise SystemExit(msg)
        for member_name in sorted(wanted):
            destination = data_dir / member_name
            destination.parent.mkdir(parents=True, exist_ok=True)
            (staging / member_name).replace(destination)
    return len(wanted)


def _report(name: str, found: Survey, files: dict[str, tuple[str, int]] | None = None) -> None:
    """Print an archive's line."""
    archive = f'{name}.tar.gz'
    size = f' {files[archive][1] / 1e6:8,.1f} MB' if files and archive in files else ''
    present = len(found.recorded) - len(found.missing)
    line = f'  {name:<16}{size}  {present:,} of {len(found.recorded):,} files present'
    if found.differing:
        line += f', {len(found.differing):,} of them differing from the deposit'
    print(line)


def _warn_differing(surveys: dict[str, Survey]) -> int:
    """Name the files that differ from the deposit's copies."""
    differing = sorted(member for found in surveys.values() for member in found.differing)
    if differing:
        named = ', '.join(differing[:SHOWN])
        if len(differing) > SHOWN:
            named += f', and {len(differing) - SHOWN:,} more'
        # the status lines first, also when stdout is a pipe
        sys.stdout.flush()
        print(
            f"\n{len(differing):,} file(s) in data/ differ from the deposit's copies and were kept: {named}. "
            'A graph regenerated under other library versions can differ from the one read by the papers. '
            "Run again with --force to replace them with the deposit's copies.",
            file=sys.stderr,
        )
    return len(differing)


def fetch(names: list[str], data_dir: Path, *, doi: str, force: bool, api: str = API) -> int:
    """Download, check, and unpack the archives not yet held in full by `data_dir`.

    Arguments:
        names: the archives to fetch, e.g. ['sbm-benchmarks'].
        data_dir: the folder they unpack into.
        doi: the deposit's DOI, or a version's.
        force: whether to replace files that differ from the deposit's copies.
        api: the records endpoint.

    Returns:
        The exit status: 1 if files that differ from the deposit's copies were kept, 0 otherwise.

    Raises:
        SystemExit: if the record lacks a file, or a file fails a check.

    """
    manifest = read_manifest()
    surveys = {name: survey(manifest[name], data_dir) for name in names}
    for name, found in surveys.items():
        _report(name, found)
    todo = [name for name, found in surveys.items() if found.wanted(force=force)]
    if not todo:
        print('\nnothing to fetch')
        return 1 if _warn_differing(surveys) else 0

    record = fetch_record(doi, api)
    files = record_files(record)
    absent = [entry for entry in [CHECKSUMS, *(f'{name}.tar.gz' for name in todo)] if entry not in files]
    if absent:
        msg = f'{_describe(record)} has no {", ".join(absent)}'
        raise SystemExit(msg)
    total = sum(files[f'{name}.tar.gz'][1] for name in todo)
    print(f'\nfetching {len(todo)} archive(s), {total / 1e6:,.0f} MB, from {_describe(record)}')

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix='.fetch-') as tmp:
        url, size = files[CHECKSUMS]
        sums = read_checksums(download(url, Path(tmp) / CHECKSUMS, size).read_text(encoding='utf-8'))
        for name in todo:
            archive = f'{name}.tar.gz'
            url, size = files[archive]
            path = download(url, Path(tmp) / archive, size)
            if sums.get(archive) != digest(path):
                msg = f"{archive} failed its SHA-256 check against the record's {CHECKSUMS}. Run again"
                raise SystemExit(msg)
            found = surveys[name]
            placed = unpack(path, name, found.recorded, found.wanted(force=force), data_dir)
            path.unlink()
            print(f'  unpacked {placed:,} file(s) into {data_dir / name}')
            found.missing.clear()
            if force:
                found.differing.clear()
    return 1 if _warn_differing(surveys) else 0


def list_record(names: list[str], data_dir: Path, *, doi: str, api: str = API) -> None:
    """Print the contents of each archive and the share of it held by `data_dir`."""
    record = fetch_record(doi, api)
    files = record_files(record)
    print(f'{_describe(record)}, {len(files)} files, of which the planted suites:\n')
    manifest = read_manifest()
    for name in names:
        _report(name, survey(manifest[name], data_dir), files)


def main() -> None:
    """Fetch the planted suites, or list them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('archives', nargs='*', help=f'of {", ".join(ARCHIVES)}. Default is all three')
    parser.add_argument('--doi', default=DEPOSIT_DOI, help="the deposit's DOI, a version's, or a record id")
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data', help='the folder to unpack into')
    parser.add_argument('--list', action='store_true', help="show each archive's contents and the share in --data-dir")
    parser.add_argument('--force', action='store_true', help="also replace files that differ from the deposit's")
    args = parser.parse_args()

    unknown = [name for name in args.archives if name not in ARCHIVES]
    if unknown:
        parser.error(f'unknown archive {unknown[0]!r}: choose from {", ".join(ARCHIVES)}')
    names = list(dict.fromkeys(args.archives)) or list(ARCHIVES)
    if args.list:
        list_record(names, args.data_dir, doi=args.doi)
        return
    sys.exit(fetch(names, args.data_dir, doi=args.doi, force=args.force))


if __name__ == '__main__':
    main()
