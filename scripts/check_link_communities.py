#!/usr/bin/env python3
"""Check `coverchecks.methods.link_communities` against the R package `linkcomm` on whole datasets.

bash scripts/build_linkcomm_rlib.sh            # once, to build the reference
python scripts/check_link_communities.py       # writes runs/link_communities_reference.json

"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import networkx as nx

from coverchecks.datasets import load_dataset
from coverchecks.methods.link_communities import (
    DENSITY,
    HEIGHT,
    HEIGHT_DECIMALS,
    link_communities,
    link_dendrogram,
)
from coverchecks.methods.wecan import DEFAULT_RLIB

ROOT = Path(__file__).resolve().parents[1]
# the height cuts compared besides the density cut
CUTS = (0.3, 0.5, 0.7, 0.8, 0.9)

LFR_FIRST_REALISATION = [
    f'lfr:lfr_mu{mu:02d}_on{on}_om2' for mu in (10, 20, 30, 40, 50, 60, 70, 75, 80) for on in (0, 100, 300, 500)
]
REAL = ['email-eu-core', *(f'wikitopcats:sub0{i}' for i in range(5))]


_DRIVER = r"""
suppressMessages({ .libPaths(c(Sys.getenv('R_LIBS_USER'), .libPaths())); library(linkcomm) })
a <- commandArgs(trailingOnly = TRUE)
el <- utils::read.table(a[1], sep = '\t', colClasses = 'character')
setwd(tempdir())
x <- getLinkCommunities(el, hcmethod = 'single', edglim = 1e9, directed = a[3] == '1',
                        dirweight = 0.5, plot = FALSE, verbose = FALSE)
nodes_of <- function(obj) lapply(split(as.character(obj$nodeclusters$node), obj$nodeclusters$cluster), sort)
quote <- function(v) paste0('[', paste0('"', v, '"', collapse = ','), ']')
covers <- function(L) paste0('[', paste(vapply(L, quote, ''), collapse = ','), ']')
cuts <- lapply(as.numeric(strsplit(a[4], ',')[[1]]), function(h) {
  y <- tryCatch(suppressMessages(newLinkCommsAt(x, cutat = h)), error = function(e) NULL)
  if (is.null(y)) list() else unname(nodes_of(y))
})
writeLines(sprintf('{"pdmax": %.17g, "n_edges": %d, "clusters": %s, "cuts": [%s]}', x$pdmax, nrow(x$edgelist),
                   covers(unname(nodes_of(x))), paste(vapply(cuts, covers, ''), collapse = ',')), a[2])
"""


def run_package(graph: nx.Graph, workdir: Path, *, directed: bool = True) -> dict:
    """Run `linkcomm` on `graph`'s edges in their order, in memory and with single linkage."""
    edges = workdir / 'edges.tsv'
    edges.write_text(''.join(f'{u}\t{v}\n' for u, v in graph.edges()))
    driver = workdir / 'driver.R'
    driver.write_text(_DRIVER)
    out = workdir / 'out.json'
    env = {**os.environ, 'R_LIBS_USER': os.environ.get('R_LIBS_USER') or str(DEFAULT_RLIB)}
    subprocess.run(['Rscript', '--vanilla', str(driver), str(edges), str(out), '1' if directed else '0',
                    ','.join(map(str, CUTS))], check=True, capture_output=True, env=env, timeout=3600)
    return json.loads(out.read_text())


def as_text(cover: list | dict) -> list[list[str]]:
    """Return a cover as sorted lists of node names, so that covers read from R and Python compare."""
    clusters = cover.values() if isinstance(cover, dict) else cover
    return sorted(sorted(str(node) for node in members) for members in clusters)


def check(name: str, data_dir: Path) -> dict:
    """Return one graph's agreement record."""
    graph = load_dataset(name, data_dir)
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        reference = run_package(graph, Path(tmp))
        package_seconds = time.perf_counter() - start
    start = time.perf_counter()
    dendrogram = link_dendrogram(graph)
    ours = link_communities(graph, cut=DENSITY)
    cuts = [
        as_text(link_communities(graph, cut=HEIGHT, height=h, removetrivial=False)) == as_text(expected)
        for h, expected in zip(CUTS, reference['cuts'], strict=True)
    ]
    ours_seconds = time.perf_counter() - start
    at = dendrogram.density_cut()
    return {
        'dataset': name,
        'links': dendrogram.n_links,
        'reverse_arcs_dropped': dendrogram.dropped_reciprocal,
        'links_agree': dendrogram.n_links == reference['n_edges'],
        'cut_height': at,
        'cut_height_package': reference['pdmax'],
        'cut_agrees': at is not None and abs(at - reference['pdmax']) < 10**-HEIGHT_DECIMALS / 2,
        'communities': len(ours),
        'cover_agrees': as_text(ours) == as_text(reference['clusters']),
        'height_cuts_agree': sum(cuts),
        'height_cuts': len(cuts),
        'package_seconds': package_seconds,
        'ours_seconds': ours_seconds,
    }


def main() -> None:
    """Check every graph and write the record."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'link_communities_reference.json')
    parser.add_argument('--datasets', nargs='*', default=LFR_FIRST_REALISATION + REAL)
    args = parser.parse_args()
    rows = []
    for name in args.datasets:
        row = check(name, args.data_dir)
        rows.append(row)
        print(json.dumps(row), flush=True)
    agreed = sum(
        r['links_agree'] and r['cut_agrees'] and r['cover_agrees'] and r['height_cuts_agree'] == r['height_cuts']
        for r in rows
    )
    payload = {
        'generated': datetime.now(UTC).isoformat(timespec='seconds'),
        'producer': 'python scripts/check_link_communities.py',
        'reference': 'linkcomm 1.0-15 (vendor/linkcomm), getLinkCommunities(hcmethod = "single", directed = TRUE, '
        'dirweight = 0.5) in memory',
        'graphs': len(rows),
        'agreed_on_everything': agreed,
        'rows': rows,
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'{agreed} of {len(rows)} graphs agree on links, cut height, cover, and every height cut -> {args.out}')


if __name__ == '__main__':
    main()
