#!/usr/bin/env python3
"""Check `coverchecks.methods.link_communities` against the R package `linkcomm` on whole datasets.

bash scripts/build_linkcomm_rlib.sh            # once, to build the reference
python scripts/check_link_communities.py       # writes runs/link_communities_reference.json

"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from test_link_communities import CUTS, as_text, run_package  # noqa: E402  # ty: ignore[import-not-found]

from coverchecks.datasets import load_dataset  # noqa: E402
from coverchecks.methods.link_communities import (  # noqa: E402
    DENSITY,
    HEIGHT,
    HEIGHT_DECIMALS,
    link_communities,
    link_dendrogram,
)

LFR_FIRST_REALISATION = [
    f'lfr:lfr_mu{mu:02d}_on{on}_om2' for mu in (10, 20, 30, 40, 50, 60, 70, 75, 80) for on in (0, 100, 300, 500)
]
REAL = ['email-eu-core', *(f'wikitopcats:sub0{i}' for i in range(5))]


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
    print(f'{agreed} of {len(rows)} graphs agree on links, cut height, cover and every height cut -> {args.out}')


if __name__ == '__main__':
    main()
