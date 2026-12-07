"""Tests for the fetcher of the deposited suites (`scripts/fetch_suites.py`).

The record is served from local files through `file://` links, so the tests need no network. The first test
checks the repository's own record of the suites against the first realization it carries.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest
from research_helpers.archive import digest, write_archive, write_checksums

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location('fetch_suites', ROOT / 'scripts' / 'fetch_suites.py')
assert _SPEC is not None
assert _SPEC.loader is not None
fetch_suites = importlib.util.module_from_spec(_SPEC)
# registered before it runs, since a dataclass looks its module up by name
sys.modules[_SPEC.name] = fetch_suites
_SPEC.loader.exec_module(fetch_suites)

REPLICATE_PREFIXES = tuple(f'r0{k}_' for k in range(1, 10))
RECORD_ID = '1234567'


def test_the_record_holds_the_first_realization_the_repository_carries() -> None:
    """The clone's planted graphs and the deposit's first realization are one set of files, with the same bytes."""
    manifest = fetch_suites.read_manifest()
    recorded = {member: value for archive in manifest.values() for member, value in archive.items()}
    assert len(recorded) == 6300
    data = ROOT / 'data'
    on_disk = {
        path.relative_to(data).as_posix()
        for folder in ('lfr-benchmarks', 'sbm-benchmarks')
        for path in (data / folder).iterdir()
        if path.is_file()
    }
    assert on_disk - recorded.keys() == set()
    assert {m for m in on_disk if digest(data / m) != recorded[m]} == set()
    first = {
        m
        for m in recorded
        if PurePosixPath(m).parts[0] != 'lfr-large' and not PurePosixPath(m).name.startswith(REPLICATE_PREFIXES)
    }
    assert first - on_disk == set()
    assert len(first) == 689


def test_the_later_realizations_are_ignored_and_the_first_is_not() -> None:
    """`.gitignore` leaves out what the deposit holds and keeps what the clone carries."""
    ignore = (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines()
    assert 'data/lfr-benchmarks/r0[1-9]_*' in ignore
    assert 'data/sbm-benchmarks/r0[1-9]_*' in ignore
    assert '!data/lfr-benchmarks/' in ignore
    assert '!data/sbm-benchmarks/' in ignore


def _member(root: Path, name: str, content: bytes) -> tuple[str, Path]:
    path = root / 'src' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return name, path


@pytest.fixture
def deposit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Write a one-archive deposit, its record, and the manifest a clone would carry."""
    members = dict(
        _member(tmp_path, name, content)
        for name, content in (
            ('sbm-benchmarks/sbm_a.json.gz', b'first realization'),
            ('sbm-benchmarks/r01_sbm_a.json.gz', b'second realization'),
            ('sbm-benchmarks/r01_sbm_index.json', b'{"index": 1}'),
        )
    )
    files = tmp_path / 'files'
    archive = write_archive(files / 'sbm-benchmarks.tar.gz', members)
    write_checksums([archive], files / 'SHA256SUMS')
    manifest = write_checksums(members.values(), tmp_path / 'src' / 'deposit_suites.sha256')
    monkeypatch.setattr(fetch_suites, 'MANIFEST', manifest)

    api = tmp_path / 'api'
    api.mkdir()
    record = {
        'id': int(RECORD_ID),
        'metadata': {'version': '1.0.0'},
        'files': [
            {'key': path.name, 'size': path.stat().st_size, 'links': {'self': path.as_uri()}}
            for path in sorted(files.iterdir())
        ],
    }
    (api / RECORD_ID).write_text(json.dumps(record), encoding='utf-8')
    data = tmp_path / 'data'
    (data / 'sbm-benchmarks').mkdir(parents=True)
    (data / 'sbm-benchmarks' / 'sbm_a.json.gz').write_bytes(b'first realization')
    return {'api': api, 'data': data, 'archive': archive, 'files': files}


def _fetch(deposit: dict[str, Path], *, force: bool = False, api: str | None = None) -> int:
    return fetch_suites.fetch(
        ['sbm-benchmarks'],
        deposit['data'],
        doi=f'10.5281/zenodo.{RECORD_ID}',
        force=force,
        api=api or deposit['api'].as_uri(),
    )


def test_a_partial_pool_is_completed_and_a_complete_one_is_not_fetched(deposit: dict[str, Path]) -> None:
    """The first run places the two missing files. The second asks nothing of the record."""
    assert _fetch(deposit) == 0
    folder = deposit['data'] / 'sbm-benchmarks'
    assert (folder / 'r01_sbm_a.json.gz').read_bytes() == b'second realization'
    assert sorted(p.name for p in folder.iterdir()) == ['r01_sbm_a.json.gz', 'r01_sbm_index.json', 'sbm_a.json.gz']
    # a record that cannot be reached shows that nothing was requested
    assert _fetch(deposit, api=(deposit['api'] / 'absent').as_uri()) == 0


def test_a_differing_file_is_kept_and_reported_unless_forced(deposit: dict[str, Path]) -> None:
    """A graph regenerated under other library versions is not overwritten silently."""
    regenerated = deposit['data'] / 'sbm-benchmarks' / 'sbm_a.json.gz'
    regenerated.write_bytes(b'regenerated')
    assert _fetch(deposit) == 1
    assert regenerated.read_bytes() == b'regenerated'
    assert (deposit['data'] / 'sbm-benchmarks' / 'r01_sbm_a.json.gz').exists()
    assert _fetch(deposit, force=True) == 0
    assert regenerated.read_bytes() == b'first realization'


def test_an_archive_that_fails_its_checksum_places_nothing(deposit: dict[str, Path]) -> None:
    sums = deposit['files'] / 'SHA256SUMS'
    sums.write_text(sums.read_text(encoding='utf-8').replace(digest(deposit['archive']), '0' * 64), encoding='utf-8')
    with pytest.raises(SystemExit, match='failed its SHA-256 check'):
        _fetch(deposit)
    assert sorted(p.name for p in deposit['data'].rglob('*')) == ['sbm-benchmarks', 'sbm_a.json.gz']


def _tar(path: Path, entries: list[tuple[str, bytes]]) -> Path:
    with tarfile.open(path, 'w:gz') as tar:
        for name, content in entries:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


@pytest.mark.parametrize(
    ('entries', 'message'),
    [
        ([('sbm-benchmarks/../escape.json.gz', b'x')], 'outside sbm-benchmarks/'),
        ([('/sbm-benchmarks/a.json.gz', b'x')], 'outside sbm-benchmarks/'),
        ([('lfr-benchmarks/a.json.gz', b'x')], 'outside sbm-benchmarks/'),
        ([('sbm-benchmarks/a.json.gz', b'x'), ('sbm-benchmarks/new.json.gz', b'y')], 'does not record'),
        ([('sbm-benchmarks/a.json.gz', b'other bytes')], 'other bytes'),
        ([], 'lacks 1 of the files'),
    ],
)
def test_an_archive_that_breaks_the_record_places_nothing(tmp_path: Path, entries: list, message: str) -> None:
    """Every member is checked before any is placed."""
    archive = _tar(tmp_path / 'sbm-benchmarks.tar.gz', entries)
    data = tmp_path / 'data'
    data.mkdir()
    recorded = {'sbm-benchmarks/a.json.gz': digest(_member(tmp_path, 'a', b'x')[1])}
    with pytest.raises(SystemExit, match=message):
        fetch_suites.unpack(archive, 'sbm-benchmarks', recorded, set(recorded), data)
    assert list(data.iterdir()) == []


def test_a_symbolic_link_is_refused(tmp_path: Path) -> None:
    archive = tmp_path / 'sbm-benchmarks.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        info = tarfile.TarInfo('sbm-benchmarks/a.json.gz')
        info.type = tarfile.SYMTYPE
        info.linkname = '/etc/passwd'
        tar.addfile(info)
    data = tmp_path / 'data'
    data.mkdir()
    with pytest.raises(SystemExit, match='not a regular file'):
        fetch_suites.unpack(archive, 'sbm-benchmarks', {'sbm-benchmarks/a.json.gz': '0' * 64}, set(), data)
    assert list(data.iterdir()) == []


@pytest.mark.parametrize(
    'doi',
    [
        '10.5281/zenodo.24541807',
        'https://doi.org/10.5281/zenodo.24541807',
        'https://zenodo.org/records/24541807/',
        '24541807',
    ],
)
def test_a_record_id_is_read_from_any_form_of_the_doi(doi: str) -> None:
    assert fetch_suites.record_id(doi) == '24541807'


def test_the_default_doi_is_the_deposit_s_concept_doi() -> None:
    """A concept DOI resolves to the latest version, so the default never names one version."""
    assert fetch_suites.record_id(fetch_suites.DEPOSIT_DOI) == '24541807'
