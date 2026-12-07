"""Registry of named datasets and their loaders."""

from __future__ import annotations

import gzip
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd


def _read_edge_table(path: Path) -> pd.DataFrame:
    """Read an edge list (can include a '# source, target' comment header)."""
    with path.open() as handle:
        first = handle.readline().strip()

    if first.startswith('#'):
        names = [part.strip() for part in first.lstrip('#').split(',')]
        return pd.read_csv(path, skiprows=1, names=names)
    return pd.read_csv(path)


def _from_edge_csv(path: Path, source: str = 'source', target: str = 'target') -> nx.DiGraph:
    """Build a DiGraph from a CSV edge list, skipping self-loops."""
    frame = _read_edge_table(path)
    graph = nx.DiGraph()
    for u, v in zip(frame[source], frame[target], strict=True):
        if u != v:
            graph.add_edge(int(u), int(v))
    return graph


# the SHA-256 of `edges.csv` in the Netzschleuder export read by the papers, which Netzschleuder has since replaced
# with a later snapshot
ADVOGATO_EDGES_SHA256 = 'a7522f659331decb987d3fbca5bbc5bf8b86b814c26407eb36f65e71cd5d4aa6'
# the Wayback Machine's capture of that export
ADVOGATO_URL = (
    'https://web.archive.org/web/20260227133427id_/https://networks.skewed.de/net/advogato/files/advogato.csv.zip'
)


def _advogato_fetch(folder: Path) -> str:
    """Return the commands that download the export read by the papers into `folder`."""
    return (
        f'  mkdir -p {folder} && cd {folder}\n'
        f'  curl -sL --compressed -o advogato.csv.zip "{ADVOGATO_URL}"\n'
        '  unzip -o advogato.csv.zip'
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _advogato(data_dir: Path, _options: dict[str, Any]) -> nx.DiGraph:
    """Load the Advogato trust network, keeping its declared-trust edge weights.

    A weight is a declared trust level (0.6, 0.8, or 1.0 in the export), not a count.

    Raises:
        FileNotFoundError: if the export has not been downloaded.
        ValueError: if `edges.csv` is not the export read by the papers.

    """
    path = data_dir / 'advogato' / 'edges.csv'
    if not path.exists():
        msg = f'{path} not found. Download it once:\n{_advogato_fetch(path.parent)}'
        raise FileNotFoundError(msg)
    if _sha256(path) != ADVOGATO_EDGES_SHA256:
        msg = (
            f'{path} is not the export read by the papers. Netzschleuder now serves a later snapshot of Advogato, '
            f"and the papers' export is kept by the Wayback Machine:\n{_advogato_fetch(path.parent)}"
        )
        raise ValueError(msg)
    frame = _read_edge_table(path)
    graph = nx.DiGraph()
    for u, v, w in zip(frame['source'], frame['target'], frame['weight'], strict=True):
        if u != v:
            graph.add_edge(int(u), int(v), weight=float(w))
    return graph


def _from_whitespace_edgelist(path: Path) -> nx.DiGraph:
    """Build a DiGraph from a whitespace-separated edge list with no header."""
    graph = nx.DiGraph()
    with path.open() as handle:
        for line in handle:
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 2:  # noqa: PLR2004
                u, v = int(parts[0]), int(parts[1])
                if u != v:
                    graph.add_edge(u, v)
    return graph


def _enron(data_dir: Path, options: dict[str, Any]) -> nx.DiGraph:
    """Load the Enron correspondence network built by `scripts/build_enron.py`.

    Nodes are addresses, so they are strings, and each edge is weighted by its message count.

    Options:
        min_weight: Keep only pairs that exchanged at least this many messages, by default 1.
        internal_only: Keep only `@enron.com` addresses, by default False.
    """
    path = data_dir / 'enron' / 'enron-edges.csv'
    if not path.exists():
        msg = f'{path} not found. Build it first:\n    python scripts/build_enron.py'
        raise FileNotFoundError(msg)

    frame = pd.read_csv(path)
    if options.get('internal_only'):
        frame = frame[frame['source'].str.endswith('@enron.com') & frame['target'].str.endswith('@enron.com')]

    counts: dict[tuple[str, str], int] = {}
    for source, target in zip(frame['source'], frame['target'], strict=True):
        if source != target:
            counts[(source, target)] = counts.get((source, target), 0) + 1

    min_weight = int(options.get('min_weight', 1))
    graph = nx.DiGraph()
    for (source, target), weight in counts.items():
        if weight >= min_weight:
            graph.add_edge(source, target, weight=weight)
    return graph


# expected location of SNAP's email-Enron edge list, and its download URL
EMAIL_ENRON_SNAP = Path('email-enron-snap') / 'email-Enron.txt.gz'
EMAIL_ENRON_SNAP_URL = 'https://snap.stanford.edu/data/email-Enron.txt.gz'


def _email_enron_snap(data_dir: Path, _options: dict[str, Any]) -> nx.DiGraph:
    """Load SNAP's undirected, unweighted email-Enron graph, each edge as a reciprocal pair."""
    path = data_dir / EMAIL_ENRON_SNAP
    if not path.exists():
        msg = (
            f'{path} not found. Fetch it with:\n    mkdir -p {path.parent} && curl -L -o {path} {EMAIL_ENRON_SNAP_URL}'
        )
        raise FileNotFoundError(msg)
    opener = gzip.open if path.suffix == '.gz' else open
    graph = nx.DiGraph()
    with opener(path, 'rt') as handle:
        for line in handle:
            if line.startswith('#') or not line.strip():
                continue
            u, v = (int(token) for token in line.split()[:2])
            if u != v:
                graph.add_edge(u, v)
                graph.add_edge(v, u)
    return graph


def _email_eu_core_fetch(folder: Path) -> str:
    """Return the commands that download the edge list and department labels of `email-eu-core` into `folder`."""
    return (
        f'  mkdir -p {folder} && cd {folder}\n'
        '  for f in email-Eu-core email-Eu-core-department-labels; '
        'do curl -L https://snap.stanford.edu/data/$f.txt.gz | gunzip > $f.txt; done'
    )


def _email_eu_core(data_dir: Path, _options: dict[str, Any]) -> nx.DiGraph:
    path = data_dir / 'email-eu-core' / 'email-Eu-core.txt'
    if not path.exists():
        msg = f'{path} not found. Download it once:\n{_email_eu_core_fetch(path.parent)}'
        raise FileNotFoundError(msg)
    return _from_whitespace_edgelist(path)


# SNAP's department label of each `email-eu-core` member
EMAIL_EU_LABELS = 'email-Eu-core-department-labels.txt'


def _email_eu_core_truth(data_dir: str | Path) -> dict[int, list[int]]:
    """Return the 42 departments of `email-eu-core` as a cover keyed by department id.

    Arguments:
        data_dir: Root data directory.

    Returns:
        Department id -> members, a partition of the nodes in the edge list.

    Raises:
        FileNotFoundError: if the label file has not been downloaded beside the edge list.

    """
    path = Path(data_dir) / 'email-eu-core' / EMAIL_EU_LABELS
    if not path.exists():
        msg = (
            f'{path} not found. It ships with the SNAP edge list. Without it this dataset has no '
            'reference cover and must be read with the no-ground-truth diagnostics instead. Download both files '
            f'once:\n{_email_eu_core_fetch(path.parent)}'
        )
        raise FileNotFoundError(msg)
    truth: dict[int, list[int]] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        node, department = (int(x) for x in line.split()[:2])
        truth.setdefault(department, []).append(node)

    # restrict to the members held by the edge list
    present = set(_email_eu_core(Path(data_dir), {}).nodes())
    restricted = {c: sorted(present.intersection(m)) for c, m in truth.items()}
    return {c: m for c, m in restricted.items() if m}


SUBSAMPLE_DIR = 'wiki-topcats-subsamples'
# the command that builds the 25 subsamples read by the papers (data/README.md)
_WIKITOPCATS_BUILD = '  python scripts/build_wikitopcats.py --data-dir {data_dir} --n 5 --extend 20'


def load_wikitopcats_subsample(data_dir: str | Path, stem: str) -> nx.DiGraph:
    """Load a pre-built wiki-topcats subsample by file stem."""
    from coverchecks.benchmarks import load_subsample  # noqa: PLC0415

    path = Path(data_dir) / SUBSAMPLE_DIR / f'{stem}.json.gz'
    if not path.exists():
        available = sorted(p.name for p in (Path(data_dir) / SUBSAMPLE_DIR).glob('*.json.gz')) or ['<none>']
        msg = (
            f'{path} not found. Build subsamples first:\n'
            f'{_WIKITOPCATS_BUILD.format(data_dir=data_dir)}\n'
            f'Available: {", ".join(available)}'
        )
        raise FileNotFoundError(msg)
    return load_subsample(path).graph


# the deposit that holds every realization of the planted suites
DEPOSIT_DOI = 'https://doi.org/10.5281/zenodo.24541807'
# message explaining why a missing realization matters
_POOLED = (
    'The repository carries the first realization of the 1,000-node suites, and the rest are in the deposit. Every '
    'planted accuracy the papers report is pooled over all of them, so a score on the first alone is not the '
    "papers' number."
)


def _sbm_path(data_dir: str | Path, stem: str) -> Path:
    """Return the path to a saved block-model benchmark."""
    from coverchecks.benchmarks import SBM_DIR  # noqa: PLC0415

    path = Path(data_dir) / SBM_DIR / f'{stem}.json.gz'
    if not path.exists():
        available = sorted(p.stem.removesuffix('.json') for p in (Path(data_dir) / SBM_DIR).glob('*.json.gz'))
        msg = (
            f'{path} not found. {_POOLED} Fetch them from the deposit ({DEPOSIT_DOI}) with\n'
            f'  python scripts/fetch_suites.py {SBM_DIR} --data-dir {data_dir}\n'
            'Regenerated, a graph is identical only under the same library versions:\n'
            f'  python scripts/build_sbm.py --data-dir {data_dir}\n'
            f'Available: {", ".join(available) or "<none>"}'
        )
        raise FileNotFoundError(msg)
    return path


def _lfr_path(data_dir: str | Path, stem: str, directory: str | None = None) -> Path:
    """Return the path to a saved LFR benchmark."""
    from coverchecks.benchmarks import LFR_DIR, LFR_LARGE_DIR  # noqa: PLC0415

    directory = directory or LFR_DIR
    path = Path(data_dir) / directory / f'{stem}.json.gz'
    if not path.exists():
        available = sorted(p.stem.removesuffix('.json') for p in (Path(data_dir) / directory).glob('*.json.gz'))
        large = ' --large' if directory == LFR_LARGE_DIR else ''
        msg = (
            f'{path} not found. {_POOLED} Fetch them from the deposit ({DEPOSIT_DOI}) with\n'
            f'  python scripts/fetch_suites.py {directory} --data-dir {data_dir}\n'
            'Regenerated, a graph is identical only under the same library versions:\n'
            f'  python scripts/build_lfr.py --data-dir {data_dir}{large}\n'
            f'Available: {", ".join(available) or "<none>"}'
        )
        raise FileNotFoundError(msg)
    return path


def _load_lfr_graph(data_dir: str | Path, stem: str) -> nx.DiGraph:
    """Load a pre-generated LFR benchmark graph by stem."""
    from coverchecks.benchmarks import load_lfr  # noqa: PLC0415

    return load_lfr(_lfr_path(data_dir, stem)).graph


def load_ground_truth(
    name: str,
    data_dir: str | Path = 'data',
    options: dict[str, Any] | None = None,
) -> dict[int, list[Any]] | None:
    """Return a dataset's reference cover, or None if it does not have one.

    Arguments:
        name: Dataset name passed to :func:`load_dataset`
        data_dir: Root data directory
        options: Loader-specific options, unused for now

    Returns:
        Cover as community ID -> list of node IDs, or None.

    """
    del options
    if name.startswith('lfr:'):
        from coverchecks.benchmarks import load_lfr  # noqa: PLC0415

        return load_lfr(_lfr_path(data_dir, name.removeprefix('lfr:'))).ground_truth

    if name.startswith('lfr-large:'):
        from coverchecks.benchmarks import LFR_LARGE_DIR, load_lfr  # noqa: PLC0415

        return load_lfr(_lfr_path(data_dir, name.removeprefix('lfr-large:'), LFR_LARGE_DIR)).ground_truth

    if name.startswith('sbm:'):
        from coverchecks.benchmarks import load_sbm  # noqa: PLC0415

        return load_sbm(_sbm_path(data_dir, name.removeprefix('sbm:'))).ground_truth

    if name == 'email-eu-core':
        return _email_eu_core_truth(data_dir)

    if not name.startswith('wikitopcats:'):
        return None

    from coverchecks.benchmarks import load_subsample  # noqa: PLC0415

    stem = name.removeprefix('wikitopcats:')
    path = Path(data_dir) / SUBSAMPLE_DIR / f'{stem}.json.gz'
    if not path.exists():
        msg = f'{path} not found. Build subsamples first:\n{_WIKITOPCATS_BUILD.format(data_dir=data_dir)}'
        raise FileNotFoundError(msg)
    return load_subsample(path).ground_truth


DATASETS: dict[str, Callable[[Path, dict[str, Any]], nx.DiGraph]] = {
    'advogato': _advogato,
    'email-eu-core': _email_eu_core,
    'enron': _enron,
    'email-enron-snap': _email_enron_snap,
}


def list_datasets() -> list[str]:
    """Return the registered dataset names."""
    return sorted(DATASETS)


# the `projection` option that presents a graph as an `nx.Graph`
# with an edge wherever either arc exists
PROJECTION_UNDIRECTED = 'undirected'


def project(graph: nx.Graph | nx.DiGraph, options: dict[str, Any]) -> nx.Graph | nx.DiGraph:
    """Return the graph requested by the projection option.

    Raises:
        ValueError: for an unknown projection, or a weighted graph.

    """
    projection = options.get('projection')
    if projection is None:
        return graph
    if projection != PROJECTION_UNDIRECTED:
        msg = f'unknown projection {projection!r}. The one defined is {PROJECTION_UNDIRECTED!r}'
        raise ValueError(msg)
    if any('weight' in data for _, _, data in graph.edges(data=True)):
        msg = 'the undirected projection is defined for unweighted graphs only'
        raise ValueError(msg)
    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes(data=True))
    undirected.add_edges_from(graph.edges())
    return undirected


def load_dataset(
    name: str, data_dir: str | Path = 'data', options: dict[str, Any] | None = None
) -> nx.Graph | nx.DiGraph:
    """Load a registered dataset as a directed graph or in the form requested by `options['projection']`.

    Arguments:
        name: Dataset name from :data:`DATASETS`, or 'edgelist:<path>' for an ad-hoc CSV
        data_dir: Root data directory
        options: Loader-specific options, and `projection`

    Returns:
        NetworkX DiGraph with self-loops removed, or its undirected projection

    """
    options = options or {}
    return project(_load_dataset(name, Path(data_dir), options), options)


def _load_dataset(name: str, data_dir: Path, options: dict[str, Any]) -> nx.DiGraph:
    """Load a registered dataset as a directed graph.

    Arguments:
        name: Dataset name from :data:`DATASETS`, or 'edgelist:<path>' for an ad-hoc CSV
        data_dir: Root data directory
        options: Loader-specific options

    Returns:
        NetworkX DiGraph with self-loops removed

    """
    if name.startswith('edgelist:'):
        return _from_edge_csv(Path(name.removeprefix('edgelist:')))

    if name.startswith('wikitopcats:'):
        return load_wikitopcats_subsample(data_dir, name.removeprefix('wikitopcats:'))

    if name.startswith('lfr:'):
        return _load_lfr_graph(data_dir, name.removeprefix('lfr:'))

    if name.startswith('lfr-large:'):
        from coverchecks.benchmarks import LFR_LARGE_DIR, load_lfr  # noqa: PLC0415

        return load_lfr(_lfr_path(data_dir, name.removeprefix('lfr-large:'), LFR_LARGE_DIR)).graph

    if name.startswith('sbm:'):
        from coverchecks.benchmarks import load_sbm  # noqa: PLC0415

        return load_sbm(_sbm_path(data_dir, name.removeprefix('sbm:'))).graph

    if name not in DATASETS:
        msg = (
            f'Unknown dataset {name!r}. Registered: {", ".join(list_datasets())}, '
            f'or a prefixed name: wikitopcats:<stem>, lfr:<stem>, lfr-large:<stem>, sbm:<stem>, or edgelist:<path>'
        )
        raise KeyError(msg)

    return DATASETS[name](data_dir, options)
