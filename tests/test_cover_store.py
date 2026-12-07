"""Tests for reading a sweep's covers from its run directory or from the deposit's archives."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from coverchecks import cover_store


@pytest.fixture
def deposit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Return an empty deposit folder, with the store's extraction state reset around the test."""
    root = tmp_path / 'deposit'
    root.mkdir()
    (tmp_path / 'cache').mkdir()
    monkeypatch.setenv(cover_store.DEPOSIT_ENV, str(root))
    monkeypatch.setenv(cover_store.CACHE_ENV, str(tmp_path / 'cache'))
    monkeypatch.delenv(cover_store.FROM_DEPOSIT_ENV, raising=False)
    monkeypatch.setattr(cover_store, '_FETCHED', set())
    monkeypatch.setattr(cover_store, '_CACHE', [])
    cover_store.archive_index.cache_clear()
    yield root
    cover_store.archive_index.cache_clear()


def _archive(root: Path, name: str, sweeps: dict[str, dict[str, dict]]) -> None:
    """Write `<name>.tar.zst` and its list as the deposit holds them, each sweep's covers under `<sweep>/covers/`."""
    tar_path = root / f'{name}.tar'
    with tarfile.open(tar_path, 'w') as tar:
        for sweep, covers in sweeps.items():
            for combination, cover in covers.items():
                data = json.dumps(cover).encode()
                info = tarfile.TarInfo(f'{sweep}/covers/{combination}.json')
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    subprocess.run(['zstd', '-q', '--rm', str(tar_path)], check=True)
    (root / f'{name}.list').write_text(''.join(f'{sweep}/covers\n' for sweep in sweeps))


def _run_dir(tmp_path: Path, sweep: str) -> Path:
    run_dir = tmp_path / 'runs' / sweep
    run_dir.mkdir(parents=True)
    return run_dir


def test_a_sweep_without_loose_covers_is_read_from_the_archive_its_list_names(deposit: Path, tmp_path: Path) -> None:
    cover = {'0': [1, 2], '1': [2, 3]}
    _archive(deposit, 'covers_aa', {'sweep_a': {'c1': cover}, 'sweep_b': {'c1': {'0': [4]}}})
    run_dir = _run_dir(tmp_path, 'sweep_a')
    assert cover_store.has_covers(run_dir)
    assert json.loads(cover_store.cover_file(run_dir, 'c1').read_text()) == cover
    assert cover_store.find_cover(run_dir, 'c2') is None
    with pytest.raises(cover_store.MissingCoversError, match='no cover file'):
        cover_store.cover_file(run_dir, 'c2')


def test_an_archive_reached_through_a_link_is_read(deposit: Path, tmp_path: Path) -> None:
    """The zstd program skips a symbolic link, so the store gives it the file the link points to."""
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    cover = {'0': [1, 2]}
    _archive(elsewhere, 'covers_aa', {'sweep_a': {'c1': cover}})
    for suffix in ('.tar.zst', '.list'):
        (deposit / f'covers_aa{suffix}').symlink_to(elsewhere / f'covers_aa{suffix}')
    run_dir = _run_dir(tmp_path, 'sweep_a')
    assert json.loads(cover_store.cover_file(run_dir, 'c1').read_text()) == cover


def test_an_unreadable_archive_is_named(deposit: Path, tmp_path: Path) -> None:
    (deposit / 'covers_aa.tar.zst').write_bytes(b'not a zstd frame')
    (deposit / 'covers_aa.list').write_text('sweep_a/covers\n')
    run_dir = _run_dir(tmp_path, 'sweep_a')
    with pytest.raises(OSError, match=r'zstd failed reading .*covers_aa\.tar\.zst'):
        cover_store.cover_file(run_dir, 'c1')


def test_loose_covers_are_read_unless_the_deposit_is_asked_for(
    deposit: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _archive(deposit, 'covers_aa', {'sweep_a': {'c1': {'0': [1]}}})
    run_dir = _run_dir(tmp_path, 'sweep_a')
    (run_dir / 'covers').mkdir()
    (run_dir / 'covers' / 'c1.json').write_text(json.dumps({'0': [2]}))
    assert json.loads(cover_store.cover_file(run_dir, 'c1').read_text()) == {'0': [2]}
    monkeypatch.setenv(cover_store.FROM_DEPOSIT_ENV, '1')
    assert json.loads(cover_store.cover_file(run_dir, 'c1').read_text()) == {'0': [1]}


def test_a_sweep_in_no_archive_or_in_two_is_refused(deposit: Path, tmp_path: Path) -> None:
    _archive(deposit, 'covers_aa', {'sweep_a': {'c1': {'0': [1]}}})
    missing = _run_dir(tmp_path, 'sweep_z')
    assert not cover_store.has_covers(missing)
    with pytest.raises(cover_store.MissingCoversError, match='in no archive'):
        cover_store.covers_dir(missing)
    _archive(deposit, 'covers_ab', {'sweep_a': {'c1': {'0': [1]}}})
    cover_store.archive_index.cache_clear()
    with pytest.raises(ValueError, match='in two archives'):
        cover_store.archive_index(deposit)
