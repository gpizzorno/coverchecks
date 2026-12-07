#!/usr/bin/env python3
"""Run overlapping modularity's logistic belonging form through the validation ladders beside the product form.

python scripts/eval_logistic_ladders.py              # runs/logistic_ladders.json

"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.metrics.weighted_overlapping_modularity import modularity_dwo


def _validation() -> Any:
    spec = importlib.util.spec_from_file_location('qv', Path(__file__).parent / 'validate_quality_measures.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['qv'] = module
    spec.loader.exec_module(module)
    return module


def both_forms(graph: Any, cover: dict[Any, list[Any]]) -> dict[str, float]:
    """Score Q_ov under its two candidate belonging forms."""
    return {
        'Q_ov': modularity_ov(graph, cover),
        'Q_ov_logistic': modularity_ov(graph, cover, belonging='logistic'),
        'Q_dwo': modularity_dwo(graph, cover),
    }


def main() -> int:
    """Score the LFR suite and the DBLP subsamples under both forms."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # `dblp-k60x10d` holds the five published subsamples and five more, all distinct
    parser.add_argument('--dblp', type=Path, nargs='+', default=[Path('data/dblp-k60x10d')])
    parser.add_argument('--out', type=Path, default=Path('runs/logistic_ladders.json'))
    args = parser.parse_args()
    qv = _validation()
    qv.measures = both_forms
    qv.cpm_windows = lambda _record: {}  # the CPM window needs counts not recorded by these two measures
    records = qv._lfr_records('index.json')  # noqa: SLF001
    for directory in args.dblp:
        dblp = qv._dblp_records(directory)  # noqa: SLF001
        for record in dblp:
            record['family'] = 'dblp'
        records += dblp
    args.out.write_text(
        json.dumps(
            {'measures': ['Q_ov', 'Q_ov_logistic', 'Q_dwo'], 'records': records},
            indent=None,
            separators=(',', ':'),
        )
        + '\n',
    )
    print(f'wrote {len(records)} records to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
