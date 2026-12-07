#!/usr/bin/env python3
"""Replay the wiki-topcats subsample screen and record what it drew, kept, and discarded.

python scripts/record_wikitopcats_screen.py      # runs/wikitopcats_screen.json

"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
from pathlib import Path
from typing import Any

from coverchecks.benchmarks.wikitopcats import load_categories, select_categories
from coverchecks.datasets import SUBSAMPLE_DIR

# parameters
SELECTION_PARAMS = (
    'min_category_size',
    'max_category_size',
    'min_shared',
    'max_categories',
    'target_nodes',
    'min_categories',
    'min_nodes',
    'disjoint',
    'random_seed',
)
# `build_subsamples`' default
MAX_ATTEMPTS_PER_SUBSAMPLE = 40
# indexes of one draw
SUBSAMPLE_INDEXES = ('index.json', 'ext_index.json')


def recorded(subsample_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the selection parameters shared by the subsamples, and each one's stem, seed, and articles."""
    index = [entry for name in SUBSAMPLE_INDEXES for entry in json.loads((subsample_dir / name).read_text())]
    records, params = [], None
    for entry in index:
        with gzip.open(subsample_dir / f'{entry["stem"]}.json.gz', 'rt', encoding='utf-8') as handle:
            payload = json.load(handle)
        mine = {key: payload['params'][key] for key in SELECTION_PARAMS}
        if params is not None and mine != params:
            msg = f'{entry["stem"]} was built with {mine}, the others with {params}'
            raise ValueError(msg)
        params = mine
        articles = {node for edge in payload['edges'] for node in edge}
        records.append({'stem': entry['stem'], 'seed_category': payload['seed_category'], 'articles': articles})
    if params is None:
        msg = f'{subsample_dir} holds no subsample'
        raise ValueError(msg)
    return params, records


def replay(catalogue_dir: Path, params: dict[str, Any], wanted: int) -> dict[str, Any]:
    """Run `build_subsamples`' selection loop and count the seeds it drew and discarded."""
    categories = load_categories(catalogue_dir, params['min_category_size'], params['max_category_size'])
    candidates = sorted(categories)
    random.Random(params['random_seed']).shuffle(candidates)
    used: set[str] = set()
    kept: list[dict[str, Any]] = []
    drawn = discarded = 0
    for seed in candidates[: wanted * MAX_ATTEMPTS_PER_SUBSAMPLE]:
        if len(kept) >= wanted:
            break
        if seed in used:
            continue
        drawn += 1
        chosen = select_categories(
            categories,
            seed,
            min_shared=params['min_shared'],
            max_categories=params['max_categories'],
            target_nodes=params['target_nodes'],
            exclude=used if params['disjoint'] else None,
        )
        pool = set().union(*(categories[name] for name in chosen))
        if len(chosen) < params['min_categories'] or len(pool) < params['min_nodes']:
            discarded += 1
            continue
        kept.append(
            {
                'seed_category': seed,
                'categories': len(chosen),
                'pool': len(pool),
                'seeds_drawn_so_far': drawn,
                'seeds_discarded_so_far': discarded,
            }
        )
        if params['disjoint']:
            used.update(chosen)
    return {'categories_in_band': len(categories), 'seeds_drawn': drawn, 'seeds_discarded': discarded, 'kept': kept}


def main() -> int:
    """Replay the screen, check it against the build record, and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--out', type=Path, default=Path('runs/wikitopcats_screen.json'))
    args = parser.parse_args()
    params, records = recorded(args.data_dir / SUBSAMPLE_DIR)
    screen = replay(args.data_dir / 'wiki-topcats', params, len(records))
    seeds = [k['seed_category'] for k in screen['kept']]
    if seeds != [r['seed_category'] for r in records]:
        msg = f'the replay kept {seeds}, the build {[r["seed_category"] for r in records]}: they have drifted apart'
        raise SystemExit(msg)
    shared = {
        f'{a["stem"]}-{b["stem"]}': len(a['articles'] & b['articles']) for a, b in itertools.combinations(records, 2)
    }
    payload = {
        'params': params,
        'max_attempts_per_subsample': MAX_ATTEMPTS_PER_SUBSAMPLE,
        'categories_in_band': screen['categories_in_band'],
        'seeds_drawn': screen['seeds_drawn'],
        'seeds_discarded': screen['seeds_discarded'],
        'subsamples': [
            {'stem': r['stem'], **k, 'articles': len(r['articles'])}
            for r, k in zip(records, screen['kept'], strict=True)
        ],
        'shared_articles': shared,
    }
    args.out.write_text(json.dumps(payload, indent=1) + '\n')
    print(
        f'{screen["seeds_drawn"]} seeds drawn, {screen["seeds_discarded"]} discarded, {len(records)} kept. '
        f'At most {max(shared.values())} articles shared by a pair. Wrote {args.out}'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
