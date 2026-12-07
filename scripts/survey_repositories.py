#!/usr/bin/env python
"""Count the Netzschleuder networks that are directed, weighted, tagged with metadata, and of at least 1,000 nodes.

python scripts/survey_repositories.py --out runs/repository_survey.json

"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.request
from pathlib import Path
from typing import Any

API = 'https://networks.skewed.de/api/nets?full=True'

# below this the catalogue is dominated by small networks
MIN_NODES = 1000

# Netzschleuder records an edge property as ``[name, type]``
_PROPERTY_PAIR = 2


def _networks(entry: dict[str, Any]) -> list[tuple[str | None, dict[str, Any]]]:
    """Return (name, analysis) per network, whether the collection holds one or many."""
    analyses = entry.get('analyses') or {}
    if analyses and 'num_vertices' not in analyses and all(isinstance(value, dict) for value in analyses.values()):
        return list(analyses.items())
    return [(None, analyses)]


def _real_weight(analysis: dict[str, Any]) -> str | None:
    """Return the type of a real-valued `weight` edge property, or None.

    `bool` is excluded. Netzschleuder records an unweighted graph's edge weight as a boolean
    presence flag, so counting it would report every unweighted network as weighted.
    """
    for prop in analysis.get('edge_properties') or []:
        if len(prop) >= _PROPERTY_PAIR and prop[0] == 'weight' and prop[1] != 'bool':
            return str(prop[1])
    return None


def main() -> int:
    """Query the catalogue, apply the filter, and write the result."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path('runs/repository_survey.json'))
    parser.add_argument('--min-nodes', type=int, default=MIN_NODES)
    args = parser.parse_args()

    with urllib.request.urlopen(API, timeout=300) as response:
        catalogue = json.loads(response.read())

    matches = []
    for name, entry in catalogue.items():
        tagged = 'Metadata' in (entry.get('tags') or [])
        for net, analysis in _networks(entry):
            if not analysis or not analysis.get('is_directed'):
                continue
            weight = _real_weight(analysis)
            if weight is None or not tagged:
                continue
            if (analysis.get('num_vertices') or 0) < args.min_nodes:
                continue
            matches.append(
                {
                    'collection': name,
                    'network': net,
                    'nodes': analysis.get('num_vertices'),
                    'edges': analysis.get('num_edges'),
                    'mean_degree': analysis.get('average_degree'),
                    'weight_type': weight,
                    'vertex_properties': analysis.get('vertex_properties'),
                },
            )

    payload = {
        'retrieved': dt.datetime.now(tz=dt.UTC).date().isoformat(),
        'source': API,
        'min_nodes': args.min_nodes,
        'collections': len(catalogue),
        'matches': matches,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'{len(catalogue)} collections, {len(matches)} match at >= {args.min_nodes} nodes')
    for match in matches:
        print(
            f'  {match["collection"]}: {match["nodes"]:,} nodes, {match["edges"]:,} edges, '
            f'mean degree {match["mean_degree"]:.0f}',
        )
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
