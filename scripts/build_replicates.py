#!/usr/bin/env python3
"""Build further realizations of every planted suite, from each graph's own recorded parameters.

python scripts/build_replicates.py --suite all --realisations 1 2 3 4 5 6 7 8 9
python scripts/build_replicates.py --suite wlfr --realisations 1
python scripts/build_replicates.py --index wenr20_index.json --realisations 1 2 3

"""

from __future__ import annotations

import argparse
import gzip
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

from coverchecks.benchmarks import LFR_DIR, LFR_LARGE_DIR, SBM_DIR, generate_lfr
from coverchecks.benchmarks.sbm import generate_sbm

# suite -> (directory, original index, replicate index suffix, dataset prefix, generator)
SUITES: dict[str, tuple[str, str, str, str, Any]] = {
    'lfr': (LFR_DIR, 'index.json', 'index.json', 'lfr', generate_lfr),
    'om3': (LFR_DIR, 'om3_index.json', 'om3_index.json', 'lfr', generate_lfr),
    'wlfr': (LFR_DIR, 'windex.json', 'windex.json', 'lfr', generate_lfr),
    'sbm': (SBM_DIR, 'sbm_index.json', 'sbm_index.json', 'sbm', generate_sbm),
}

# generator seeds are `SEED_BASE + r`. The original suites were built at 42, so no replicate
# shares a seed with realization 0 or with another replicate
SEED_BASE = 1000


def _kwargs(params: dict[str, Any], generator: Any, data_dir: Path = Path('data')) -> dict[str, Any]:
    """Return the recorded parameters accepted by the generator, without the seed."""
    accepted = set(inspect.signature(generator).parameters) - {'seed'}
    kwargs = {k: v for k, v in params.items() if k in accepted}
    if generator is generate_lfr and not params.get('weighted'):
        kwargs.pop('weight_mu', None)
    if params.get('weight_distribution') == 'empirical':
        from coverchecks.benchmarks.weight_samples import load_weight_sample  # noqa: PLC0415

        kwargs['weight_sample'] = load_weight_sample(params['weight_sample_name'], data_dir)
    return kwargs


_REPLICATE_INDEX = re.compile(r'^r[0-9]{2}_')


def suite_spec(suite: str, data_dir: Path = Path('data')) -> tuple[str, str, str, str, Any]:
    """Resolve a suite, named by `SUITES` key or by its index file, to its `SUITES`-style tuple.

    Raises:
        ValueError: if the index is itself a replicate's (`r01_...`): replicates are built from
            realization 0, never from another replicate.
        FileNotFoundError: if the index is in neither suite directory, or in both.

    """
    if suite in SUITES:
        return SUITES[suite]
    if _REPLICATE_INDEX.match(suite):
        msg = f'{suite} is a replicate index. Build replicates from the realization-0 index'
        raise ValueError(msg)
    families = [
        (LFR_DIR, 'lfr', generate_lfr),
        (LFR_LARGE_DIR, 'lfr-large', generate_lfr),
        (SBM_DIR, 'sbm', generate_sbm),
    ]
    found = [(d, prefix, gen) for d, prefix, gen in families if (data_dir / d / suite).exists()]
    if len(found) != 1:
        msg = f'{suite} found in {len(found)} suite directories under {data_dir}. It must be in one'
        raise FileNotFoundError(msg)
    directory, prefix, generator = found[0]
    return directory, suite, suite, prefix, generator


def _stored(path: Path) -> dict[str, Any]:
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        return json.load(handle)


def verify_generator(path: Path, generator: Any, data_dir: Path = Path('data')) -> None:
    """Regenerate a stored graph at its own seed and require it to match exactly.

    Raises:
        RuntimeError: if the edges, weights, or planted cover differ.

    """
    payload = _stored(path)
    rebuilt = generator(**_kwargs(payload['params'], generator, data_dir), seed=payload['params']['seed'])
    weighted = bool(payload.get('weighted'))
    stored_edges = sorted(tuple(e) for e in payload['edges'])
    rebuilt_edges = sorted(
        (int(u), int(v), float(d.get('weight', 1.0))) if weighted else (int(u), int(v))
        for u, v, d in rebuilt.graph.edges(data=True)
    )
    stored_cover = {int(k): sorted(v) for k, v in payload['ground_truth'].items()}
    rebuilt_cover = {int(k): sorted(v) for k, v in rebuilt.ground_truth.items()}
    if stored_edges != rebuilt_edges or stored_cover != rebuilt_cover:
        msg = (
            f'{path.name} does not regenerate from its recorded parameters: the generator has '
            'changed since the suite was built, so replicates would not share its generator'
        )
        raise RuntimeError(msg)


def build(suite: str, realisation: int, data_dir: Path, *, force: bool = False) -> Path:
    """Write one realization of one suite and its index. Return the index path.

    Raises:
        FileExistsError: if a replicate graph already exists and `force` is not set.

    """
    directory, index_name, index_suffix, prefix, generator = suite_spec(suite, data_dir)
    root = data_dir / directory
    originals = json.loads((root / index_name).read_text())
    tag = f'r{realisation:02d}_'
    seed = SEED_BASE + realisation
    rows = []
    for original in originals:
        source = original['stem']
        payload = _stored(root / f'{source}.json.gz')
        benchmark = generator(**_kwargs(payload['params'], generator, data_dir), seed=seed)
        stem = tag + source
        path = root / f'{stem}.json.gz'
        if path.exists() and not force:
            msg = f'{path} exists. Pass --force to overwrite'
            raise FileExistsError(msg)
        benchmark.save(path)
        row = {
            'stem': stem,
            'dataset': f'{prefix}:{stem}',
            'realisation': realisation,
            'generator_seed': seed,
            'source_stem': source,
            **benchmark.describe(),
        }
        if benchmark.params.get('weighted'):
            row['weight_mu'] = benchmark.params.get('weight_mu')
        row.update({k: benchmark.params[k] for k in ('topology', 'weight_exponent') if k in benchmark.params})
        rows.append(row)
    index = root / f'{tag}{index_suffix}'
    index.write_text(json.dumps(rows, indent=2, default=str))
    return index


def main() -> int:
    """Verify each suite's generator, then write the requested realizations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--suite', choices=[*SUITES, 'all'], default=None)
    which.add_argument(
        '--index',
        nargs='+',
        default=None,
        help='realization-0 suite index file(s), e.g. wenr20_index.json',
    )
    parser.add_argument('--realisations', type=int, nargs='+', default=list(range(1, 10)))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    if any(r < 1 for r in args.realisations):
        print('realization 0 is the original suite. Replicates start at 1', file=sys.stderr)
        return 1
    everything = list(SUITES) if args.suite in (None, 'all') else [args.suite]
    suites = list(args.index) if args.index else everything
    for suite in suites:
        directory, index_name, _, _, generator = suite_spec(suite, args.data_dir)
        first = json.loads((args.data_dir / directory / index_name).read_text())[0]['stem']
        verify_generator(args.data_dir / directory / f'{first}.json.gz', generator, args.data_dir)
        for realisation in args.realisations:
            index = build(suite, realisation, args.data_dir, force=args.force)
            print(f'{suite}: realisation {realisation} (seed {SEED_BASE + realisation}) -> {index}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
