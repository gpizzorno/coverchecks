"""Tests of the generated tables and figures: what an emitter may read, and how a missing result fails."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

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

    root = Path(__file__).resolve().parents[1]
    named = {script for command in sources.PRODUCERS.values()
             for script in re.findall(r'scripts/[A-Za-z0-9_/]+\.py', command)}
    assert len(named) > 20, 'the commands no longer name scripts this way'
    assert not {script for script in named if not (root / script).exists()}, 'producer script is absent'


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
