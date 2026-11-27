#!/usr/bin/env python
"""Generate the directed LFR benchmark suite with planted overlapping communities.

python scripts/build_lfr.py                 # 24 graphs, mu x on, n=1000
python scripts/build_lfr.py --weighted      # the same suite with edge weights
python scripts/build_lfr.py --n-nodes 5000 --prefix lfr5k

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coverchecks.benchmarks import LFR_DIR, LFR_LARGE_DIR, generate_lfr

# mu spans easy to nearly-undetectable; on spans none to half the nodes overlapping.
DEFAULT_MU = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
DEFAULT_ON_FRACTION = (0.0, 0.1, 0.3, 0.5)


def stem_for(mu: float, on: int, om: int, topology: str = 'planted') -> str:
    """Return the file stem, e.g. ``lfr_mu20_on300_om2``, loaded as ``lfr:<stem>``.

    A randomised topology is ``lfr_rand_on300_om2``: its mu shaped only the construction, and a stem
    that named it would describe a mixing the graph does not have.
    """
    if topology == 'random':
        return f'lfr_rand_on{on}_om{om}'
    return f'lfr_mu{round(mu * 100):02d}_on{on}_om{om}'


def _parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--n-nodes', type=int, default=1000)
    parser.add_argument('--mu', type=float, nargs='*', default=list(DEFAULT_MU))
    parser.add_argument(
        '--on-fraction',
        type=float,
        nargs='*',
        default=list(DEFAULT_ON_FRACTION),
        help='fractions of nodes placed in more than one community',
    )
    parser.add_argument('--om', type=int, nargs='*', default=[2], help='communities per overlapping node')
    parser.add_argument('--average-degree', type=float, default=15.0)
    parser.add_argument(
        '--max-degree',
        type=int,
        default=None,
        help='largest degree; default 3 x average. Its internal share (1 - mu) x '
        'max-degree must fit inside --max-community, which is what caps it on '
        'the dense rungs of the timing ladder',
    )
    parser.add_argument('--min-community', type=int, default=30)
    parser.add_argument('--max-community', type=int, default=100)
    parser.add_argument(
        '--reciprocity',
        type=float,
        default=0.0,
        help='fraction of edges given a reverse partner; wiki-topcats runs 28-43%%',
    )
    parser.add_argument('--weighted', action='store_true', help='attach edge weights')
    parser.add_argument(
        '--weight-mu',
        type=float,
        default=None,
        help='weight mixing, held constant across the mu sweep so the two channels stay '
        'separable; default 0.3 (~2.3x internal/external). 0.5 is signal-free and '
        'above that the signal inverts',
    )
    parser.add_argument(
        '--weight-sample',
        default=None,
        metavar='NAME',
        help='draw weights from data/weight-samples/NAME.json.gz (e.g. '
        'enron-internal, advogato), tilted toward larger values inside '
        'communities, instead of from the power law; implies '
        '--weighted',
    )
    parser.add_argument(
        '--topology',
        choices=['planted', 'random'],
        default='planted',
        help='random: rewire every edge by degree-preserving swaps, so the planted '
        'cover survives only in the weights; implies --weighted and '
        'takes one --mu, which shapes only the construction',
    )
    parser.add_argument(
        '--weight-spread',
        choices=['powerlaw', 'none'],
        default='powerlaw',
        help='none: every internal edge one weight and every external edge another, '
        'with no spread within either (the weight-only check of tests/test_oslom.py)',
    )
    parser.add_argument(
        '--large',
        action='store_true',
        help=f'write to data/{LFR_LARGE_DIR} (gitignored), loaded as lfr-large:<stem>; '
        'for the 10,000- and 50,000-node suites',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prefix', default='', help='prepended to every stem')
    return parser


def _resolve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[float] | None:
    """Apply the options that imply others; return the weight sample, if one was named."""
    sample = None
    if args.weight_sample is not None:
        from coverchecks.benchmarks.weight_samples import load_weight_sample  # noqa: PLC0415

        sample = load_weight_sample(args.weight_sample, args.data_dir)
        args.weighted = True
    if args.topology == 'random':
        args.weighted = True
        if len(args.mu) != 1:
            parser.error('--topology random takes one --mu: it shapes only the construction')
    if args.weight_spread == 'none':
        args.weighted = True
    return sample


def main() -> int:
    """Generate every combination in the suite and report the realised properties."""
    parser = _parser()
    args = parser.parse_args()

    out_dir = Path(args.data_dir) / (LFR_LARGE_DIR if args.large else LFR_DIR)
    dataset_prefix = 'lfr-large' if args.large else 'lfr'
    summary = []
    sample = _resolve(parser, args)

    header = (
        f'{"stem":30}{"nodes":>7}{"edges":>7}{"k":>6}{"comms":>7}'
        f'{"mu_req":>8}{"mu_real":>9}{"ovl%":>7}{"memb":>6}{"recip%":>8}'
    )
    print(header)
    print('-' * len(header))

    for mu in args.mu:
        for fraction in args.on_fraction:
            on = round(fraction * args.n_nodes)
            for om in args.om:
                if on == 0 and om != args.om[0]:
                    continue  # om is meaningless without overlapping nodes
                effective_om = om if on else 2
                benchmark = generate_lfr(
                    n_nodes=args.n_nodes,
                    mu=mu,
                    average_degree=args.average_degree,
                    max_degree=args.max_degree,
                    min_community=args.min_community,
                    max_community=args.max_community,
                    on=on,
                    om=effective_om,
                    reciprocity=args.reciprocity,
                    weighted=args.weighted,
                    weight_mu=args.weight_mu,
                    weight_sample=sample,
                    weight_sample_name=args.weight_sample,
                    weight_exponent=None if args.weight_spread == 'none' else 1.5,
                    topology=args.topology,
                    seed=args.seed,
                )
                stem = args.prefix + stem_for(mu, on, effective_om, args.topology)
                benchmark.save(out_dir / f'{stem}.json.gz')

                d = benchmark.describe()
                gap = d['realised_mu'] - mu
                flag = '  <-- mu gap' if abs(gap) > 0.06 else ''  # noqa: PLR2004
                print(
                    f'{stem:30}{d["n_nodes"]:7d}{d["n_edges"]:7d}{d["mean_degree"]:6.1f}'
                    f'{d["n_communities"]:7d}{mu:8.2f}{d["realised_mu"]:9.3f}'
                    f'{d["overlap_pct"]:7.1f}{d["mean_memberships"]:6.2f}'
                    f'{d["reciprocity_pct"]:8.1f}{flag}',
                )
                row = {'stem': stem, 'dataset': f'{dataset_prefix}:{stem}', **d}
                if args.weighted:
                    # the contrast parameter the weights were drawn with
                    # `describe()` carries the realised share and contrast
                    row['weight_mu'] = benchmark.params['weight_mu']
                row.update({k: benchmark.params[k] for k in ('topology', 'weight_exponent') if k in benchmark.params})
                summary.append(row)

    index = out_dir / f'{args.prefix}index.json'
    built = {row['stem'] for row in summary}
    kept = [
        row
        for row in (json.loads(index.read_text()) if index.exists() else [])
        if row['stem'] not in built and (out_dir / f'{row["stem"]}.json.gz').exists()
    ]
    index.write_text(json.dumps(sorted([*kept, *summary], key=lambda row: row['n_nodes']), indent=2, default=str))
    print(f'\nWrote {len(summary)} benchmarks and {index} ({len(kept)} earlier rows kept)')
    print(f'Use as:  {dataset_prefix}:<stem>   e.g.  {dataset_prefix}:' + summary[0]['stem'] if summary else '')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
