"""Tests of the generated tables and figures: what an emitter may read, and how a missing result fails."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from research_helpers.results import Results

from coverchecks.report import sources
from coverchecks.report.comparison import comparison
from coverchecks.report.comparison.figures import comparison_figures
from coverchecks.report.comparison.tables import comparison_tables
from coverchecks.report.criteria.figures import criteria_figures
from coverchecks.report.criteria.tables import criteria_tables

# --- the boundary ---------------------------------------------------------------------------

def test_a_missing_result_names_the_command_that_produces_it(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(sources.MissingResultError, match=r'scripts/build_corpora\.py'):
        sources.run('corpora.json')


def test_an_unknown_result_still_points_somewhere(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    with pytest.raises(sources.MissingResultError, match=r'no producer is registered'):
        sources.run('not_a_known_result.json')


def test_every_producer_names_a_file_that_could_exist() -> None:
    assert all(name.endswith('.json') for name in sources.PRODUCERS)


def test_the_registry_is_consistent_in_both_directions() -> None:
    """Every result read by name has a producer, and every producer names a script that is here."""
    pattern = r"run\('([A-Za-z0-9_.\-/]+)'\)"
    package = sorted(Path(sources.__file__).parent.glob('*.py'))
    read = set(re.findall(pattern, ''.join(path.read_text() for path in package)))
    assert len(read) > 20, 'the accessors no longer match this pattern; fix the pattern, not the test'
    assert not read - set(sources.PRODUCERS), 'read by name with no producer'

    # every command split into words, and every script it names found from the root, a bare name included
    results = Results('runs', sources.PRODUCERS)
    assert len(results.scripts()) > 20, 'the commands no longer name scripts'
    assert not results.missing_scripts(Path(__file__).resolve().parents[1]), 'producer script is absent'


def test_no_producer_command_is_abbreviated() -> None:
    """An elided command reads as one a reader can run, but cannot be run as written."""
    assert not [name for name, command in sources.PRODUCERS.items() if '...' in command or '\u2026' in command]


def test_a_result_file_is_registered_once() -> None:
    """A second command for a registered file is refused, rather than replacing the first or being dropped."""
    name = next(iter(sources.PRODUCERS))
    for register in (
        lambda: sources.PRODUCERS.__setitem__(name, 'python scripts/other.py'),
        lambda: sources.PRODUCERS.setdefault(name, 'python scripts/other.py'),
        lambda: sources.PRODUCERS.update({name: 'python scripts/other.py'}),
    ):
        with pytest.raises(ValueError, match='already registered'):
            register()
    assert sources.PRODUCERS[name] != 'python scripts/other.py'


# --- what the emitters produce ---------------------------------------------------------------

def test_the_table_registry_uses_label_prefixes() -> None:
    """The label names the file, so a wrong prefix writes to the wrong place."""
    assert criteria_tables.labels
    assert all(label.startswith('tab:') for label in criteria_tables.labels)


def test_the_figure_registry_uses_label_prefixes() -> None:
    assert criteria_figures.labels
    assert all(label.startswith('fig:') for label in criteria_figures.labels)


def test_each_document_builds_and_reads_its_floats_in_directories_of_its_own() -> None:
    """The two papers' floats are built and installed in separate directories.

    Three labels (``tab:corpora``, ``tab:cover-shape``, and ``tab:weight-arms``) are registered by both documents with
    a different emitter in each, and a label names its file. The comparison paper's directories are set in
    ``[tool.research-helpers.documents.comparison]``.
    """
    shared = set(criteria_tables.labels) & set(comparison_tables.labels)
    assert shared, 'no label is in both documents any longer, so nothing here can collide'
    assert comparison.registries == (comparison_tables, comparison_figures)

    criteria = {criteria_tables.build_dir(), criteria_figures.build_dir(),
                criteria_tables.install_dir(), criteria_figures.install_dir()}
    companion = {comparison.build_dir(comparison_tables), comparison.build_dir(comparison_figures),
                 comparison.install_dir(comparison_tables), comparison.install_dir(comparison_figures)}
    assert criteria.isdisjoint(companion)


# --- the figures' bytes ---------------------------------------------------------------------------


def test_a_figure_is_written_from_its_pixels_alone() -> None:
    """The PNG holds the header, the resolution, the data, and the end, and decodes to the pixels Agg drew."""
    import io  # noqa: PLC0415
    import struct  # noqa: PLC0415

    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from research_helpers.figures import apply_style, render, subplots  # noqa: PLC0415

    from coverchecks.report.common import _png  # noqa: PLC0415

    held = plt.get_fignums()
    apply_style(width='column')
    figure, ax = subplots()
    ax.plot([0, 1, 2], [0, 1, 0], marker='o')
    written = _png(figure)
    drawn = np.asarray(Image.open(io.BytesIO(render(figure, tight=False))).convert('RGBA'))

    chunks, at = [], 8
    while at < len(written):
        length, kind = struct.unpack('>I4s', written[at:at + 8])
        chunks.append(kind)
        at += 12 + length
    assert written[:8] == b'\x89PNG\r\n\x1a\n'
    assert chunks == [b'IHDR', b'pHYs', b'IDAT', b'IEND']
    image = Image.open(io.BytesIO(written))
    assert round(image.info['dpi'][0]) == 300
    assert np.array_equal(np.asarray(image.convert('RGBA')), drawn)
    assert plt.get_fignums() == held


def test_no_figure_is_drawn_through_pyplot() -> None:
    """A GUI backend resizes a pyplot figure to whole screen pixels, so every emitter draws on `figures.subplots`."""
    import inspect  # noqa: PLC0415

    for registry in (criteria_figures, comparison_figures):
        module = inspect.getmodule(next(iter(registry)).emitter)
        assert module is not None
        assert 'pyplot' not in inspect.getsource(module), module
