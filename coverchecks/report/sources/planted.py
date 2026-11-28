"""Module for reading the planted and reference graphs."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean
from typing import Any

from coverchecks.report.sources import core
from coverchecks.report.sources.core import PRODUCERS, MissingResultError, run
from coverchecks.report.sources.corpus import _index

# location of the planted suites' index files under `data/`
PLANTED_INDEX_DIRS = ('lfr-benchmarks', 'sbm-benchmarks', 'lfr-large')
WEIGHTED_CORPORA: dict[str, tuple[str, dict[str, Any]]] = {
    'Advogato': ('advogato', {}),
    'Enron (internal)': ('enron', {'internal_only': True, 'min_weight': 1}),
}
# the indexes of the 25 wiki-topcats subsamples
REFERENCE_INDEXES = ('wiki-topcats-subsamples/index.json', 'wiki-topcats-subsamples/ext_index.json')
PRODUCERS['wikitopcats_screen.json'] = 'python scripts/record_wikitopcats_screen.py'


def measure_planted_graphs(data_dir: Path = core.DATA) -> list[dict[str, Any]]:
    """Read the index of every planted suite.

    Returns:
        One record per graph, with the index it came from.

    Raises:
        MissingResultError: if no index is found at all.
        ValueError: if two indexes record the same stem.

    """
    rows: list[dict[str, Any]] = []
    for directory in PLANTED_INDEX_DIRS:
        for path in sorted((data_dir / directory).glob('*index.json')):
            rows += [{'index': f'{directory}/{path.name}', **row} for row in json.loads(path.read_text())]
    if not rows:
        msg = f'no planted suite indexes under {data_dir}; build the benchmarks first'
        raise MissingResultError(msg)
    seen: dict[str, str] = {}
    for row in rows:
        if row['stem'] in seen:
            msg = f'{row["stem"]} is in both {seen[row["stem"]]} and {row["index"]}'
            raise ValueError(msg)
        seen[row['stem']] = row['index']
    return rows


def measure_corpus_weights(data_dir: Path = core.DATA) -> list[dict[str, Any]]:
    """Measure how far node strength departs from degree on each weighted dataset."""
    from statistics import pstdev  # noqa: PLC0415

    from coverchecks.datasets import load_dataset  # noqa: PLC0415

    def variation(values: list[float]) -> float:
        return pstdev(values) / fmean(values)

    rows = []
    for corpus, (name, options) in WEIGHTED_CORPORA.items():
        graph = load_dataset(name, data_dir, options)
        degree, strength = dict(graph.degree()), dict(graph.degree(weight='weight'))
        nodes = [node for node in graph if degree[node] > 0]
        rows.append(
            {
                'corpus': corpus,
                'cv_strength_over_cv_degree': variation([strength[n] for n in nodes])
                / variation([degree[n] for n in nodes]),
                'cv_strength_per_degree': variation([strength[n] / degree[n] for n in nodes]),
            }
        )
    return rows


def measure_reference_graphs(data_dir: Path = core.DATA) -> list[dict[str, Any]]:
    """Read the indexes of the reference-cover subsamples.

    Raises:
        MissingResultError: if an index is missing.

    """
    rows: list[dict[str, Any]] = []
    for name in REFERENCE_INDEXES:
        rows += [{'index': name, **row} for row in _index(data_dir / name)]
    return rows


def wikitopcats_screen() -> dict[str, Any]:
    """Read the replayed wiki-topcats subsample screen."""
    return run('wikitopcats_screen.json')


def reference_graphs(*, first_five: bool = False) -> list[dict[str, Any]]:
    """Return the reference-cover subsamples as `build_corpora.py` measured them.

    Arguments:
        first_five: return only the first five wiki-topcats subsamples.

    """
    rows = run('reference_graphs.json')
    return [row for row in rows if row['index'] == REFERENCE_INDEXES[0]] if first_five else rows
