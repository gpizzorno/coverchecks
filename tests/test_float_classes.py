r"""Tests for the tables' float classes and positions: the placement registries, the environments, and `place()`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import cast

import pytest
from research_helpers.build import Registry

from coverchecks.report.common import BOTTOM, FULL, LEFT, POSITIONS, RIGHT, TBP, WRAP, place
from coverchecks.report.comparison.tables import COMPARISON_PLACEMENT, comparison_tables
from coverchecks.report.criteria.tables import CRITERIA_PLACEMENT, criteria_tables


@dataclass(frozen=True)
class Document:
    """One document's tables: their classes and positions, and the registry that emits them."""

    name: str
    placement: dict[str, tuple[str, str]]
    registry: Registry


CRITERIA = Document('criteria', CRITERIA_PLACEMENT, criteria_tables)
COMPARISON = Document('comparison', COMPARISON_PLACEMENT, comparison_tables)
DOCUMENTS = pytest.mark.parametrize('document', [CRITERIA, COMPARISON], ids=lambda document: document.name)


@DOCUMENTS
def test_every_table_has_a_placement_and_none_is_stale(document: Document) -> None:
    assert set(document.placement) == set(document.registry.labels)
    assert all(position in POSITIONS.get(kind, ()) for kind, position in document.placement.values())


@pytest.mark.parametrize(('document', 'label'), [(document, label) for document in (CRITERIA, COMPARISON)
                                                 for label in sorted(document.placement)],
                         ids=lambda value: value.name if isinstance(value, Document) else value)
def test_each_class_gets_its_environment(document: Document, label: str) -> None:
    body = cast(str, document.registry[label].emitter())
    kind, position = document.placement[label]
    opening = {FULL: f'\\begin{{table}}[{position}]', WRAP: f'\\begin{{wraptable}}{{{position}}}{{0pt}}'}
    assert body.startswith(opening[kind] + '\n')
    if kind == WRAP:
        assert 'tabulary' not in body
        assert 'tabularx' not in body, 'a wrapped table is set at its natural width'
    else:
        assert re.search(r'\\begin\{(tabular\*|tabularx|tabulary)\}\{\\textwidth\}', body), 'exactly the text width'
    # the emitter itself is unchanged, and only the registry places its float
    assert document.registry[label].emitter.__wrapped__().startswith(('\\begin{table}[H]', '\\begin{table*}[t]'))  # ty: ignore[missing-attribute]


def test_a_table_in_both_documents_may_be_in_a_different_class_in_each() -> None:
    shared = set(CRITERIA_PLACEMENT) & set(COMPARISON_PLACEMENT)
    assert {'tab:corpora', 'tab:cover-shape', 'tab:weight-arms'} <= shared
    assert CRITERIA_PLACEMENT['tab:hub-depth'] == (FULL, TBP)
    assert cast(str, criteria_tables['tab:hub-depth'].emitter()).startswith('\\begin{table}[tbp]')


def test_place_keeps_the_table_and_drops_the_stray_spaces() -> None:
    emitted = ('\\begin{table*}[t]\n \\centering\n \\sffamily\\footnotesize\n \\setlength{\\tabcolsep}{3pt}\n'
               ' \\begin{tabulary}{\\textwidth}{LrR}\n  a & 1 & 2 \\\\\n \\end{tabulary}\n'
               ' \\caption{C.}\n \\label{tab:x}\n\\end{table*}\n')
    wrapped = place(emitted, (WRAP, RIGHT))
    assert '\\begin{tabular}{lrr}' in wrapped
    assert '\\end{tabular}' in wrapped
    assert ' \\setlength{\\tabcolsep}{3pt}%\n' in wrapped, 'a newline in an \\hbox is a space beside the table'
    assert '\\centering' not in wrapped
    full = place(emitted, (FULL, TBP))
    assert '\\begin{tabulary}{\\textwidth}{LrR}' in full, 'a tabulary that can wrap keeps doing so'
    plain = emitted.replace('tabulary}{\\textwidth}{LrR}', 'tabulary}{\\textwidth}{lrr}')
    assert '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrr}' in place(plain, (FULL, TBP))
    with pytest.raises(ValueError, match='unknown placement'):
        place(emitted, ('margin', TBP))
    with pytest.raises(ValueError, match='unknown placement'):
        place(emitted, (FULL, RIGHT))  # a side is a wrap's, not a float's specifier


def test_place_sets_the_position() -> None:
    """The position is the float's placement specifier or the wrap's side."""
    emitted = ('\\begin{table}[H]\n \\begin{tabular}{lr}\n  a & 1 \\\\\n \\end{tabular}\n'
               ' \\caption{C.}\n \\label{tab:x}\n\\end{table}\n')
    assert place(emitted, (FULL, BOTTOM)).startswith('\\begin{table}[b!]\n')
    assert place(emitted, (WRAP, LEFT)).startswith('\\begin{wraptable}{L}{0pt}\n')


def test_place_reads_a_column_specification_that_nests_braces() -> None:
    # `@{\hspace{10pt}}` nests braces two deep, and a reading one level deep would leave such a table a tabulary
    # with no column to wrap, never stretched to the text width
    emitted = (
        '\\begin{table*}[t]\n \\sffamily\\footnotesize\n'
        ' \\begin{tabulary}{\\textwidth}{cc@{\\hspace{10pt}}cc}\n  a & b & c & d \\\\\n \\end{tabulary}\n'
        ' \\caption{C.}\n \\label{tab:x}\n\\end{table*}\n'
    )
    full = place(emitted, (FULL, TBP))
    assert '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}cc@{\\hspace{10pt}}cc}' in full
    assert 'tabulary' not in full
    wrapping = emitted.replace('{cc@{', '{cL@{')
    assert '\\begin{tabulary}{\\textwidth}{cL@{\\hspace{10pt}}cc}' in place(wrapping, (FULL, TBP)), 'a column that wraps'
    assert '\\begin{tabular}{cl@{\\hspace{10pt}}cc}' in place(wrapping, (WRAP, RIGHT))
