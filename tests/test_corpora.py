"""The datasets: the index and its table, the deposited planted suites, and the wiki-topcats subsamples.

The repository survey's and WECAN's findings, read from result files that no float reads, are checked here too.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import cast

import pytest

from coverchecks.report import sources
from coverchecks.report.comparison.tables import comparison_tables
from coverchecks.report.criteria.tables import criteria_tables


@pytest.mark.parametrize(
    ('name', 'matches'),
    [
        ('dblp_k60_seed920.json.gz', 1),
        ('dblp_k60_seed1562.json.gz', 1),
        ('dblp_k5_seed920.json.gz', 0),
        ('dblp_k150_seed920.json.gz', 0),
    ],
)
def test_the_dblp_suite_excludes_the_granularity_sweep(name: str, matches: int, tmp_path: Path) -> None:
    """The granularity sweep writes k5 to k150 into the same directory, and only k60 is the criteria paper's dataset."""
    (tmp_path / name).touch()

    assert len(list(tmp_path.glob(sources.DBLP_SUITE))) == matches


def test_the_corpora_index_round_trips(tmp_path: Path, monkeypatch) -> None:
    row = {
        'name': 'Toy',
        'graphs': 2,
        'nodes': 10,
        'edges': 20,
        'directed': True,
        'weighted': False,
        'truth': 'planted',
        'role': 'R1',
    }
    (tmp_path / 'corpora.json').write_text(json.dumps([row]))
    monkeypatch.setattr(sources, 'RUNS', tmp_path)

    (corpus,) = sources.corpora()

    assert corpus.name == 'Toy'
    assert corpus.graphs == 2


@pytest.mark.parametrize(('values', 'expected'), [([3], 3), ([1, 3], 2), ([1, 2, 3], 2), ([1, 2, 3, 10], 2)])
def test_median_of_a_family(values: list[int], expected: int) -> None:
    assert sources._median(values) == expected  # noqa: SLF001


def test_the_corpora_table_is_a_latex_float() -> None:
    body = cast('str', criteria_tables['tab:corpora'].emitter())

    assert r'\label{tab:corpora}' in body
    assert body.rstrip().endswith(r'\end{table}')


def test_the_corpora_table_spans_the_text_width() -> None:
    """Seven columns do not fit a 220 pt half width, so the table spans the full text width in both papers."""
    for registry in (criteria_tables, comparison_tables):
        # the comparison paper's copy is placed at the foot of its page
        assert cast('str', registry['tab:corpora'].emitter()).startswith(r'\begin{table}[')
        assert r'\begin{tabularx}{\textwidth}' in cast('str', registry['tab:corpora'].emitter())


def test_the_corpora_table_reports_every_corpus() -> None:
    """Each paper's table lists exactly the datasets that its roles name."""
    from coverchecks.report.common import (  # noqa: PLC0415
        CORPUS_ROLES,
        CORPUS_TABLE_NAMES,
        corpus_cell,
    )

    bodies = {'criteria': cast('str', criteria_tables['tab:corpora'].emitter()),
              'comparison': cast('str', comparison_tables['tab:corpora'].emitter())}
    names = {corpus.name for corpus in sources.corpora()}
    assert names == set(CORPUS_ROLES['criteria']) | set(CORPUS_ROLES['comparison'])
    for document, body in bodies.items():
        for name in names:
            # a planted family prints under its table name ('LFR, 2M'), and a real dataset under its printed one
            # ('Enron, internal')
            printed = corpus_cell(CORPUS_TABLE_NAMES.get(name, sources.printed_name(name)))
            # two datasets print under one name, the criteria paper's first five wiki-topcats subsamples and the
            # comparison paper's 25, told apart by the count in the Graphs column
            sharing = [other for other in names
                       if corpus_cell(CORPUS_TABLE_NAMES.get(other, sources.printed_name(other))) == printed]
            assert (printed in body) == any(other in CORPUS_ROLES[document] for other in sharing), (document, name)
    assert re.search(r'\\corpus\{wiki-topcats\} & [^&]*& 5 &', bodies['criteria'])
    assert re.search(r'\\corpus\{wiki-topcats\} & [^&]*& 25 &', bodies['comparison'])


@pytest.mark.parametrize('pool', ['base', pytest.param('replicates', marks=pytest.mark.deposit)])
def test_the_planted_suites_are_deposited_with_their_covers(pool: str) -> None:
    """Every deposited planted graph holds its edge list and its planted cover.

    `data/` is otherwise gitignored, and these two directories are carved out of it. The base realization ships with
    the repository and the ten-realization pool is in the deposit, so the pool is checked separately and skipped when
    absent.
    """
    root = Path(__file__).resolve().parents[1] / 'data'
    for suite in ('lfr-benchmarks', 'sbm-benchmarks'):
        paths = sorted((root / suite).glob('*.json.gz'))
        replicate = re.compile(r'^r\d\d_')
        graphs = [p for p in paths if bool(replicate.match(p.name)) == (pool == 'replicates')]
        if pool == 'replicates' and not graphs:
            pytest.skip('the ten-realisation pool is deposited rather than shipped; fetch it to run this')  # ty: ignore[too-many-positional-arguments]
        assert graphs, f"{suite}'s {pool} is not deposited"
        for path in graphs:
            with gzip.open(path) as handle:
                keys = json.loads(handle.read()).keys()
            assert 'edges' in keys, path.name
            assert 'ground_truth' in keys, path.name


def test_the_survey_and_wecan_findings_hold_in_their_files() -> None:
    """The repository survey has exactly one match, and WECAN's fitted k runs from 1 to 3 and is 1 in eight fits."""
    survey = sources.run('repository_survey.json')
    assert len(survey['matches']) == 1, 'the "exactly one" claim needs exactly one match'

    wecan = [row['k'] for row in sources.run('wlfr_wecan.json') if row.get('k') is not None]
    assert (min(wecan), max(wecan)) == (1, 3), wecan
    assert sum(1 for k in wecan if k == 1) == 8


def test_the_criteria_paper_keeps_five_wiki_topcats_subsamples_and_the_comparison_paper_twenty_five() -> None:
    """The comparison paper pools 25 subsamples, and the criteria paper's intervals and `tab:transfer` pool five."""
    corpora = {c.name: c for c in sources.corpora()}
    assert corpora['wiki-topcats'].graphs == 25
    assert corpora['wiki-topcats, first five'].graphs == 5
    five = sources.reference_graphs(first_five=True)
    assert [g['stem'] for g in five] == [f'sub0{i}' for i in range(5)]
    assert len(sources.reference_graphs()) == 25
    assert sources.planted_communities('wiki-topcats') == (52, 60)
    low, high = sources.planted_communities('wiki-topcats', pooled=True)
    assert low <= 52
    assert high == 60


def test_the_screen_keeps_the_five_readable_within_the_draw_of_twenty_five() -> None:
    """The draw continues to 25, and the screen of the first five, seven seeds drawn and two discarded, is recorded."""
    screen = sources.wikitopcats_screen()
    kept = screen['subsamples']
    assert len(kept) == 25 == screen['seeds_drawn'] - screen['seeds_discarded']
    assert (kept[4]['seeds_drawn_so_far'], kept[4]['seeds_discarded_so_far']) == (7, 2)
    assert max(v for k, v in screen['shared_articles'].items() if k.count('sub') == 2) == 4
