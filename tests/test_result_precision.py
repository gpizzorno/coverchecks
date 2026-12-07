"""Results are stored at full precision and rounded only when printed.

The files already stored rounded are listed in `ROUNDED_LEGACY` and exempt, and a file stored again at full
precision leaves the list.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / 'runs'

# result files stored rounded
# `planted_graphs.json` inherits the rounded index statistics of the suite build scripts, and `reference_graphs.json`
# those of the wiki-topcats subsamples' index
ROUNDED_LEGACY = frozenset({
    'advogato_diagnostics.json', 'advogato_diagnostics_r3.json', 'advogato_diagnostics_r3_permuted.json',
    'enron_diagnostics.json', 'enron_diagnostics_dwo.json', 'enron_diagnostics_permuted.json',
    'enron_diagnostics_sampled.json', 'enron_full_diagnostics.json', 'enron_full_diagnostics_dwo.json',
    'enron_full_diagnostics_sampled.json', 'enron_full_relabel.json', 'enron_hub_conditioning.json',
    'enron_hub_conditioning_r10h10.json', 'enron_hub_conditioning_r10h50.json', 'lfr_oslom.json', 'om3_cddawn.json',
    'planted_graphs.json', 'reference_graphs.json', 'sbm_cddawn.json', 'timing.json', 'wlfr_oslom.json',
})

# result families whose short values are exact by construction, exempt by prefix while their producers round nothing
# `recovery_selected_` holds shares of a 1,000-node graph's nodes or memberships at the selected setting, which a
# partition (Leiden), and covers that are nearly partitions, leave at three decimals (every short value in the om2
# files equals a fraction with a denominator below 5,000)
# `dcsbm_overlap_blocks.json` holds mixing levels, planted-overlap percentages, means of five seeds' integer group
# counts, and shares of 100, 300, or 500 planted overlapping nodes averaged over five seeds, so every value is a
# fraction with a denominator of at most 2,500
EXACT_BY_CONSTRUCTION = ('recovery_selected_', 'dcsbm_overlap_blocks')
EXACT_PRODUCERS = tuple(Path(__file__).resolve().parents[1] / 'scripts' / name
                        for name in ('eval_collapse_methods.py', 'eval_dcsbm_overlap_blocks.py'))

# a file is read as rounded when most of its fractional values, at least 20, carry four decimals or fewer
# a majority, since values exact at few decimals occur (a share of 0.5)
MIN_VALUES = 20
ROUNDED_SHARE = 0.5


def _floats(value: object) -> list[float]:
    if isinstance(value, float):
        return [value]
    if isinstance(value, dict):
        return [f for v in value.values() for f in _floats(v)]
    if isinstance(value, list):
        return [f for v in value for f in _floats(v)]
    return []


def _rounded_share(path: Path) -> float | None:
    fractional = [v for v in _floats(json.loads(path.read_text()))
                  if math.isfinite(v) and v != int(v) and abs(v) < 1e6]
    if len(fractional) < MIN_VALUES:
        return None
    short = sum(1 for v in fractional if 'e' not in repr(v) and len(repr(abs(v)).split('.')[-1]) <= 4)
    return short / len(fractional)


def _result_files() -> list[Path]:
    return sorted(RUNS.glob('*.json')) + sorted((RUNS / 'c9').glob('*.json'))


def test_no_new_result_file_is_stored_rounded() -> None:
    offenders = []
    for path in _result_files():
        share = _rounded_share(path)
        name = str(path.relative_to(RUNS))
        if (share is not None and share > ROUNDED_SHARE and name not in ROUNDED_LEGACY
                and not name.startswith(EXACT_BY_CONSTRUCTION)):
            offenders.append(f'{name} ({share:.0%} of values at four decimals or fewer)')
    assert not offenders, 'store full precision and round in the emitter: ' + ', '.join(offenders)


def test_a_legacy_file_reproduced_at_full_precision_leaves_the_list() -> None:
    stale = []
    for name in ROUNDED_LEGACY:
        path = RUNS / name
        share = _rounded_share(path) if path.exists() else None
        if share is not None and share <= ROUNDED_SHARE:
            stale.append(name)
    assert not stale, f'no longer rounded. Remove from ROUNDED_LEGACY: {stale}'


def test_the_exempt_producers_round_nothing() -> None:
    rounding = [path.name for path in EXACT_PRODUCERS if 'round(' in path.read_text()]
    assert not rounding, f'an exempt family is rounded by {rounding}'

