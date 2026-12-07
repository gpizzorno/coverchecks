"""The real networks on disk are the versions read by the papers.

Each network is downloaded from its publisher (`data/README.md`), which can replace a file without notice, as
Netzschleuder did with Advogato. `data/real_networks.sha256` records every downloaded file as the papers read it.
These tests compare the files on disk with it, and the graphs built from them with the measurements in `runs/`.
Each skips a network that has not been downloaded or built.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from research_helpers.results import MissingResultError

from coverchecks.datasets import load_dataset
from coverchecks.report.sources import measure_reference_graphs
from coverchecks.report.sources.core import DBLP_DIR, DBLP_SUITE
from coverchecks.report.sources.corpus import _median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RECORDED = {row['name']: row for row in json.loads((ROOT / 'runs' / 'corpora.json').read_text())}

# the real networks of `runs/corpora.json`, loaded as `measure_corpora` loads them
NETWORKS = {
    'email-Eu-core': ('email-eu-core', {}),
    'Advogato': ('advogato', {}),
    'Enron (internal)': ('enron', {'internal_only': True, 'min_weight': 1}),
    'Enron (unrestricted)': ('enron', {'internal_only': False, 'min_weight': 1}),
}


def _listed() -> list[tuple[str, str]]:
    """Return each file of the manifest as `(path under data/, SHA-256)`."""
    rows = []
    for line in (DATA / 'real_networks.sha256').read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            rows.append((name, digest))
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _stats(path: Path) -> dict:
    with gzip.open(path) as handle:
        return json.load(handle)['stats']


def test_the_manifest_lists_every_file_the_loaders_read() -> None:
    names = {name for name, _ in _listed()}
    assert {
        'email-eu-core/email-Eu-core.txt',
        'email-eu-core/email-Eu-core-department-labels.txt',
        'wiki-topcats/wiki-topcats.txt',
        'wiki-topcats/wiki-topcats-categories.txt',
        'DBLP/com-dblp.ungraph.txt',
        'DBLP/com-dblp.all.cmty.txt',
        'advogato/edges.csv',
        'enron/enron_mail_20150507.tar.gz',
        'email-enron-snap/email-Enron.txt.gz',
    } <= names


@pytest.mark.network
@pytest.mark.parametrize(('name', 'digest'), _listed(), ids=[name for name, _ in _listed()])
def test_a_downloaded_file_is_the_one_read_by_the_papers(name: str, digest: str) -> None:
    path = DATA / name
    if not path.exists():
        pytest.skip(f'{name} is not downloaded (data/README.md)')  # ty: ignore[too-many-positional-arguments]
    assert _sha256(path) == digest, f'{name} is not the file read by the papers (data/real_networks.sha256)'


@pytest.mark.network
@pytest.mark.parametrize('corpus', NETWORKS)
def test_a_downloaded_network_measures_as_recorded(corpus: str) -> None:
    dataset, options = NETWORKS[corpus]
    try:
        graph = load_dataset(dataset, DATA, options)
    except FileNotFoundError:
        pytest.skip(f'{corpus} is not downloaded (data/README.md)')  # ty: ignore[too-many-positional-arguments]
    recorded = RECORDED[corpus]
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (recorded['nodes'], recorded['edges'])


@pytest.mark.network
def test_the_built_wikitopcats_subsamples_measure_as_recorded() -> None:
    try:
        rows = measure_reference_graphs(DATA)
    except MissingResultError:
        pytest.skip('the wiki-topcats subsamples are not built (data/README.md)')  # ty: ignore[too-many-positional-arguments]
    assert rows == json.loads((ROOT / 'runs' / 'reference_graphs.json').read_text())


@pytest.mark.network
def test_the_built_dblp_subsamples_measure_as_recorded() -> None:
    paths = sorted((DATA / DBLP_DIR).glob(DBLP_SUITE))
    if not paths:
        pytest.skip('the DBLP subsamples are not built (data/README.md)')  # ty: ignore[too-many-positional-arguments]
    stats = [_stats(path) for path in paths]
    recorded = RECORDED['DBLP co-authorship']
    measured = (len(stats), _median([s['n_nodes'] for s in stats]), _median([s['n_edges'] for s in stats]))
    assert measured == (recorded['graphs'], recorded['nodes'], recorded['edges'])
