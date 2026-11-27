#!/usr/bin/env python
"""Generate the second planted family, a directed, degree-corrected block model with overlap.

python scripts/build_sbm.py                       # the 36-graph suite mirroring LFR's
python scripts/build_sbm.py --prefix probe_ --mu 0.3 --on-fraction 0.1

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coverchecks.benchmarks import SBM_DIR, generate_sbm

# the LFR suite's grid, so the two families line up graph for graph
DEFAULT_MU = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8)
DEFAULT_ON_FRACTION = (0.0, 0.1, 0.3, 0.5)


def stem_for(mu: float, on: int, om: int) -> str:
    """Return the file stem, e.g. ``sbm_mu20_on300_om2``, loaded as ``sbm:<stem>``."""
    return f'sbm_mu{round(mu * 100):02d}_on{on}_om{om}'


def main() -> int:
    """Generate every combination in the suite and report the realised properties."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--n-nodes', type=int, default=1000)
    parser.add_argument('--mu', type=float, nargs='*', default=list(DEFAULT_MU))
    parser.add_argument('--on-fraction', type=float, nargs='*', default=list(DEFAULT_ON_FRACTION))
    parser.add_argument('--om', type=int, nargs='*', default=[2])
    parser.add_argument('--average-degree', type=float, default=15.0)
    parser.add_argument('--min-community', type=int, default=30)
    parser.add_argument('--max-community', type=int, default=100)
    parser.add_argument('--sigma', type=float, default=0.7, help='lognormal spread of the degree propensities')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--prefix',
        default='sbm_',
        help='prepended to the index name, not the stems (those already start '
        "'sbm_'). Defaults to 'sbm_' so the index is sbm_index.json: a "
        "bare index.json would collide with the LFR suite's, which lives in "
        'a different directory under the same name',
    )
    args = parser.parse_args()

    out_dir = Path(args.data_dir) / SBM_DIR
    summary = []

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
                    continue
                effective_om = om if on else 2
                benchmark = generate_sbm(
                    n_nodes=args.n_nodes,
                    mu=mu,
                    average_degree=args.average_degree,
                    min_community=args.min_community,
                    max_community=args.max_community,
                    on=on,
                    om=effective_om,
                    sigma=args.sigma,
                    seed=args.seed,
                )
                stem = stem_for(mu, on, effective_om)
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
                summary.append({'stem': stem, 'dataset': f'sbm:{stem}', **d})

    index = out_dir / f'{args.prefix}index.json'
    index.write_text(json.dumps(summary, indent=2, default=str))
    print(f'\nWrote {len(summary)} benchmarks and {index}')
    print('Use as:  sbm:<stem>   e.g.  sbm:' + summary[0]['stem'] if summary else '')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
