#!/usr/bin/env python3
"""Run Lázár et al.'s overlapping modularity through the validation ladders.

python scripts/eval_lazar_ladders.py                 # runs/lazar_ladders.json

"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo


def _module(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# the definition-exact implementation used for the 33-cover cdlib check
lazar = _module('public_q_ov', 'check_public_q_ov.py').lazar


def lazar_and_q_ov(graph: Any, cover: dict[Any, list[Any]]) -> dict[str, float]:
    """Score Lázár's measure on the undirected view beside Q_ov."""
    undirected = nx.Graph(graph) if graph.is_directed() else graph
    return {
        'Lazar': lazar(undirected, [list(members) for members in cover.values()]),
        'Q_ov': modularity_ov(graph, cover),
        'Q_dwo': modularity_dwo(graph, cover),
    }


def main() -> int:
    """Score the LFR suite and the DBLP subsamples."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # `dblp-k60x10d` holds the five published subsamples and five more, all distinct
    parser.add_argument('--dblp', type=Path, nargs='+', default=[Path('data/dblp-k60x10d')])
    parser.add_argument('--out', type=Path, default=Path('runs/lazar_ladders.json'))
    args = parser.parse_args()
    qv = _module('qv', 'validate_quality_measures.py')
    qv.measures = lazar_and_q_ov
    qv.cpm_windows = lambda _record: {}  # the CPM window needs counts not recorded by these measures
    records = qv._lfr_records('index.json')  # noqa: SLF001
    for directory in args.dblp:
        dblp = qv._dblp_records(directory)  # noqa: SLF001
        for record in dblp:
            record['family'] = 'dblp'
        records += dblp
    args.out.write_text(
        json.dumps({'measures': ['Lazar', 'Q_ov', 'Q_dwo'], 'records': records}, indent=None, separators=(',', ':'))
        + '\n',
    )
    print(f'wrote {len(records)} records to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
