#!/usr/bin/env python3
"""Emit the scripts for the real-data and timing campaigns.

python scripts/make_realdata_jobs.py   # -> configs/realdata/SUBMIT_*.sh

"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

OUT_DIR = Path('configs/realdata')
SEEDS = list(range(42, 62))
HEADROOM = 2.5
# OSLOM per-seed cost at 10/50 over 3/3
DEPTH_FACTOR_10_50 = 3.1

# corpus -> (preset, --mem-per-cpu by method, measured seconds per seed at 3/3 by arm, 10/50 by arm where measured)
CORPORA: dict[str, dict] = {
    'enron': {
        'preset': 'enron',
        'mem': {'oslom': '8G', 'slpa': '6G'},
        'd3': {'uo': 759.1, 'wo': 209.3, 'us': 18.0, 'ws': 18.9},
        'd10_50': {},
    },
    'enron-full': {
        'preset': 'enron-full',
        'mem': {'oslom': '16G', 'slpa': '4G'},
        'd3': {'uo': 1679.9, 'wo': 507.1, 'us': 217.0, 'ws': 215.0},
        'd10_50': {},
    },
    'advogato': {
        'preset': 'advogato',
        'mem': {'oslom': '1G', 'slpa': '8G'},
        'd3': {'uo': 131.0, 'wo': 39.2, 'us': 47.7, 'ws': 47.4},
        'd10_50': {'uo': 407.7, 'wo': 129.6},
    },
}
DEPTHS = {'r3h3': ['--oslom-runs', '3'], 'r10h50': ['--oslom-runs', '10', '--oslom-higher-runs', '50']}
CONTROLS = {
    'real': [],
    **{f'perm{s}': ['--permute-weights', str(s)] for s in range(1, 6)},
    'constant': ['--constant-weights'],
}
# stability over twenty seeds is 190 pairs per metric
STABILITY_HOURS = {'enron': 1.0, 'enron-full': 3.0, 'advogato': 0.5}

HUB_CONNECTOR = 'jeff.skilling@enron.com'
HUB_OPTIONS = '{"internal_only": true, "min_weight": 1}'
# (depth label, flags, estimated seconds per OSLOM run on Enron internal). 3/3 is measured (759 s)
HUB_DEPTHS = [
    ('r3h3', ['--oslom-runs', '3'], 760.0),
    ('r5h5', ['--oslom-runs', '5'], 1270.0),
    ('r10h10', ['--oslom-runs', '10'], 2050.0),
    ('r10h50', ['--oslom-runs', '10', '--oslom-higher-runs', '50'], 2400.0),
    ('r20h50', ['--oslom-runs', '20', '--oslom-higher-runs', '50'], 4000.0),
]
HUB_ARMS = 6


def walltime(hours: float) -> tuple[str, str]:
    """Return (`-t`, partition flag) for an estimate: `shared` up to three days, else `intermediate`."""
    need = hours * HEADROOM
    for limit, label in ((8, '0-08:00'), (24, '1-00:00'), (48, '2-00:00'), (72, '3-00:00')):
        if need <= limit:
            return label, ''
    days = min(14, math.ceil(need / 24))
    return f'{days}-00:00', '-p intermediate '


def _line(hours: float, mem: str, script: str, args: list[str]) -> str:
    time, partition = walltime(hours)
    return f'sbatch -t {time} {partition}--mem-per-cpu={mem} scripts/slurm/script.sbatch {script} ' + ' '.join(args)


def c3_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for every job of `SUBMIT_realdata_arms.sh`."""
    jobs = []
    seeds = ['--seeds', *map(str, SEEDS)]
    for corpus, spec in CORPORA.items():
        for control, control_flags in CONTROLS.items():
            arms = ['uo', 'wo', 'us', 'ws'] if control == 'real' else ['wo', 'ws']
            for arm in arms:
                weighted, method = arm[0] == 'w', 'oslom' if arm[1] == 'o' else 'slpa'
                arm_name = f'{"weighted" if weighted else "unweighted"}:{method}'
                depths = DEPTHS if method == 'oslom' else {'': []}
                for depth, depth_flags in depths.items():
                    per_seed = spec['d3'][arm]
                    if depth == 'r10h50':
                        per_seed = spec['d10_50'].get(arm, per_seed * DEPTH_FACTOR_10_50)
                    hours = per_seed * len(SEEDS) / 3600 + STABILITY_HOURS[corpus]
                    stem = '_'.join(filter(None, [corpus, method, arm_name.split(':', maxsplit=1)[0], control, depth]))
                    out = f'runs/c3/{stem}.json'
                    args = [
                        '--preset',
                        spec['preset'],
                        '--arms',
                        arm_name,
                        *seeds,
                        *depth_flags,
                        *control_flags,
                        '--timeout',
                        '86400',
                        '--keep-covers',
                        '--out',
                        out,
                    ]
                    jobs.append((out, hours, _line(hours, spec['mem'][method], 'scripts/eval_diagnostics.py', args)))
    return jobs


def c6_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for every job of `SUBMIT_hub_depth.sh`: one per (depth, rule)."""
    jobs = []
    for depth, flags, per_run in HUB_DEPTHS:
        for rule in range(1, HUB_ARMS + 1):
            # one profiling run per job, at seed 42
            hours = per_run * (len(SEEDS) + 1) / 3600
            out = f'runs/c6/enron_hub_conditioning_{depth}_rule{rule}.json'
            args = [
                '--dataset',
                'enron',
                '--options',
                f"'{HUB_OPTIONS}'",
                '--connector',
                HUB_CONNECTOR,
                '--seeds',
                *map(str, SEEDS),
                *flags,
                '--rules',
                str(rule),
                '--timeout',
                '86400',
                '--keep-covers',
                '--out',
                out,
            ]
            jobs.append(
                (
                    out,
                    hours,
                    # 4G: peak 1.3 GB sampled, exact Omega up to 1.1 GiB
                    _line(hours, '4G', 'scripts/eval_hub_conditioning.py', args),
                ),
            )
    return jobs


# per-seed cost of the `SUBMIT_mall_enron.sh` jobs, scaled from Enron full
MALL_SECONDS = {'r3h3': 1680.0, 'r10h50': 1680.0 * DEPTH_FACTOR_10_50}


def c11_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for the two jobs of `SUBMIT_mall_enron.sh`."""
    jobs = []
    for depth, flags in (('r10h50', []), ('r3h3', ['--oslom-runs', '3'])):
        hours = MALL_SECONDS[depth] * 10 / 3600
        out = f'runs/c11_undir/mall_enron_{depth}.json'
        args = [*flags, '--keep-covers', '--out', out]
        # 1G: the `oslom_dir` run peaked at 0.36 GB (sacct).
        jobs.append((out, hours, _line(hours, '1G', 'scripts/eval_mall_enron.py', args)))
    return jobs


# laptop seconds per graph of the `SUBMIT_werw_replication.sh` jobs
C10_GRAPH_SECONDS = {0.1: 240.0, 0.2: 250.0, 0.3: 261.0, 0.4: 295.0, 0.5: 330.0, 0.6: 430.0}
# laptop to cluster, measured on `lfr_mu60_on500_om2` (255 s in-array against 153 s)
LAPTOP_TO_CLUSTER = 1.67


def c10_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for every job of `SUBMIT_werw_replication.sh`: one per (cell, mu)."""
    jobs = []
    for gamma, beta in ((2, 1), (2, 2), (3, 1), (3, 2)):
        for k in (15, 20, 25):
            for sizes in ('S', 'B'):
                for mu, seconds in C10_GRAPH_SECONDS.items():
                    hours = seconds * LAPTOP_TO_CLUSTER * 10 / 3600
                    out = f'runs/c10_undir/werw_g{gamma}_b{beta}_k{k}_{sizes}_mu{round(mu * 100)}.json'
                    args = [
                        '--gamma',
                        str(gamma),
                        '--beta',
                        str(beta),
                        '--k',
                        str(k),
                        '--sizes',
                        sizes,
                        '--mu',
                        str(mu),
                        '--out',
                        out,
                    ]
                    # 1G: the `oslom_dir` run peaked at 0.33 GB (sacct)
                    jobs.append((out, hours, _line(hours, '1G', 'scripts/eval_werw_replication.py', args)))
    return jobs


# seconds per call at 50,000 nodes from `runs/timing.json`
TIMING_50K = {
    'OSLOM': (4262.0, 1.55),
    'SLPA': (21.0, 1.01),
    'Leiden': (10.0, 1.14),
    'ego-splitting': (89.0, 1.09),
    'CD-DAWN': (161.0, 1.02),
}
TIMING_SIZES = (100_000, 200_000, 500_000)
TIMING_DENSITY = {10: None, 30: None, 60: 142}  # average degree -> max degree (None: 3 x average)
TIMING_CALL_LIMIT = 4 * 86400


# validation-ladder hours per graph (`SUBMIT_large_ladders.sh`)
LADDER_HOURS = {'lfr10k': 0.1, 'lfr50k': 2.0}


def c14_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for the ladders of `SUBMIT_large_ladders.sh`, one job per index."""
    jobs = []
    for suite, realisations, graphs in (('lfr10k', 5, 36), ('lfr50k', 3, 24)):
        for r in range(realisations):
            index = f'{suite}_index.json' if r == 0 else f'r{r:02d}_{suite}_index.json'
            hours = LADDER_HOURS[suite] * graphs
            out = f'runs/c14/qv_{index.removesuffix(".json")}.json'
            args = ['--large', '--index', index, '--out', out]
            jobs.append((out, hours, _line(hours, '64G', 'scripts/validate_quality_measures.py', args)))
    return jobs


def c15_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for every job of `SUBMIT_timing_ladder.sh`."""
    jobs = []
    for method, (at_50k, exponent) in TIMING_50K.items():
        slug = method.lower().replace('-', '')
        for size in TIMING_SIZES:
            per_call = at_50k * (size / 50_000) ** exponent / 3600
            seed_groups = [[42], [43], [44]] if per_call > 12 else [[42, 43, 44]]  # noqa: PLR2004
            for seeds in seed_groups:
                tag = f'_s{seeds[0]}' if len(seeds) == 1 else ''
                out = f'runs/c15/timing_{slug}_{size // 1000}k{tag}.json'
                args = [
                    '--large',
                    '--prefix',
                    'scale_',
                    '--sizes',
                    str(size),
                    '--methods',
                    method,
                    '--seeds',
                    *map(str, seeds),
                    '--timeout',
                    str(TIMING_CALL_LIMIT),
                    '--resume',
                    '--out',
                    out,
                ]
                jobs.append(
                    (out, per_call * len(seeds), _line(per_call * len(seeds), '64G', 'scripts/eval_timing.py', args)),
                )
        for degree in TIMING_DENSITY:
            # cost grows with edges, the 50,000-node rung at average degree 15 is the anchor
            hours = (
                sum(at_50k * (n / 50_000) ** exponent * (degree / 15) ** exponent for n in (10_000, 50_000)) * 3 / 3600
            )
            out = f'runs/c15/timing_{slug}_k{degree}.json'
            args = [
                '--large',
                '--prefix',
                f'scale_k{degree}_',
                '--sizes',
                '10000',
                '50000',
                '--methods',
                method,
                '--timeout',
                str(TIMING_CALL_LIMIT),
                '--resume',
                '--out',
                out,
            ]
            jobs.append((out, hours, _line(hours, '32G', 'scripts/eval_timing.py', args)))
    return jobs


# the OSLOM cells of `runs/c15/`
C15_SECOND_SERIES = {'200k': 7.2 * 3600, '500k': 22.6 * 3600, 'k60': (834 + 9051) / 2}


def c15_calibration_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) re-timing the `holy8a` cells of `runs/c15/` on `holy7c`."""
    jobs = []
    for rung, (mem, limit) in (('200k', ('3G', '1-00:00')), ('500k', ('6G', '3-00:00'))):
        size = int(rung.removesuffix('k')) * 1000
        for seed in (42, 43, 44):
            out = f'runs/c15cal/timing_oslom_{rung}_s{seed}.json'
            args = [
                '--large',
                '--prefix',
                'scale_',
                '--sizes',
                str(size),
                '--methods',
                'OSLOM',
                '--seeds',
                str(seed),
                '--timeout',
                str(TIMING_CALL_LIMIT),
                '--resume',
                '--out',
                out,
            ]
            hours = C15_SECOND_SERIES[rung] / 3600
            jobs.append(
                (
                    out,
                    hours,
                    f'sbatch -t {limit} -p shared --mem-per-cpu={mem} scripts/slurm/script.sbatch '
                    f'scripts/eval_timing.py ' + ' '.join(args),
                ),
            )
    out = 'runs/c15cal/timing_oslom_k60.json'
    args = [
        '--large',
        '--prefix',
        'scale_k60_',
        '--sizes',
        '10000',
        '50000',
        '--methods',
        'OSLOM',
        '--timeout',
        str(TIMING_CALL_LIMIT),
        '--resume',
        '--out',
        out,
    ]
    hours = C15_SECOND_SERIES['k60'] * 6 / 3600
    jobs.append(
        (
            out,
            hours,
            'sbatch -t 1-00:00 -p shared --mem-per-cpu=2G scripts/slurm/script.sbatch '
            'scripts/eval_timing.py ' + ' '.join(args),
        ),
    )
    return jobs


# CPMd and link communities, timed on the ladders of `SUBMIT_timing_ladder.sh` at their documented defaults
FAMILY_TIMING_50K = {'CPMd': (60.0, 1.1), 'link communities': (200.0, 1.2)}
FAMILY_SLUGS = {'CPMd': 'cpmd', 'link communities': 'linkcomm'}
# --mem-per-cpu per (method, rung), at about 1.5 times the peak measured on a laptop
FAMILY_MEMORY = {
    ('CPMd', 'ladder'): '4G',
    ('CPMd', '100k'): '4G',
    ('CPMd', '200k'): '6G',
    ('CPMd', '500k'): '12G',
    ('CPMd', 'k10'): '4G',
    ('CPMd', 'k30'): '16G',
    ('CPMd', 'k60'): '32G',
    ('link communities', 'ladder'): '8G',
    ('link communities', '100k'): '8G',
    ('link communities', '200k'): '16G',
    ('link communities', '500k'): '36G',
    ('link communities', 'k10'): '8G',
    ('link communities', 'k30'): '16G',
    ('link communities', 'k60'): '28G',
}
# one call is capped below the `shared` partition's three days
FAMILY_CALL_LIMIT = 71 * 3600


def c20_timing_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for the CPMd and link-communities timing cells, all in `shared`."""
    jobs = []
    for method, (at_50k, exponent) in FAMILY_TIMING_50K.items():
        slug = FAMILY_SLUGS[method]
        quoted = f"'{method}'" if ' ' in method else method
        ladder = (
            sum(at_50k * (n / 50_000) ** exponent for n in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000)) * 3 / 3600
        )
        out = f'runs/c20/timing_{slug}.json'
        jobs.append(
            (
                out,
                ladder,
                _line(
                    ladder,
                    FAMILY_MEMORY[method, 'ladder'],
                    'scripts/eval_timing.py',
                    ['--methods', quoted, '--resume', '--out', out],
                ),
            ),
        )
        for size in TIMING_SIZES:
            hours = at_50k * (size / 50_000) ** exponent * 3 / 3600
            out = f'runs/c20/timing_{slug}_{size // 1000}k.json'
            args = [
                '--large',
                '--prefix',
                'scale_',
                '--sizes',
                str(size),
                '--methods',
                quoted,
                '--seeds',
                '42',
                '43',
                '44',
                '--timeout',
                str(FAMILY_CALL_LIMIT),
                '--resume',
                '--out',
                out,
            ]
            jobs.append(
                (out, hours, _line(hours, FAMILY_MEMORY[method, f'{size // 1000}k'], 'scripts/eval_timing.py', args)),
            )
        for degree in TIMING_DENSITY:
            if method == 'CPMd' and degree == 60:  # noqa: PLR2004
                for seed in (42, 43, 44):
                    out = f'runs/c20/timing_{slug}_k{degree}_s{seed}.json'
                    args = [
                        '--large',
                        '--prefix',
                        f'scale_k{degree}_',
                        '--sizes',
                        '10000',
                        '--methods',
                        quoted,
                        '--seeds',
                        str(seed),
                        '--timeout',
                        str(FAMILY_CALL_LIMIT),
                        '--resume',
                        '--out',
                        out,
                    ]
                    # expected to run to the cap
                    capped = FAMILY_CALL_LIMIT / 3600 / HEADROOM
                    jobs.append(
                        (out, capped, _line(capped, FAMILY_MEMORY[method, 'k60'], 'scripts/eval_timing.py', args)),
                    )
                continue
            hours = (
                sum(at_50k * (n / 50_000) ** exponent * (degree / 15) ** exponent for n in (10_000, 50_000)) * 3 / 3600
            )
            out = f'runs/c20/timing_{slug}_k{degree}.json'
            args = [
                '--large',
                '--prefix',
                f'scale_k{degree}_',
                '--sizes',
                '10000',
                '50000',
                '--methods',
                quoted,
                '--timeout',
                str(FAMILY_CALL_LIMIT),
                '--resume',
                '--out',
                out,
            ]
            jobs.append((out, hours, _line(hours, FAMILY_MEMORY[method, f'k{degree}'], 'scripts/eval_timing.py', args)))
    return jobs


# CoDA on the same ladders, at the stock driver's fixed K of 100, its documented default
CODA_SECONDS_PER_ARC_PASS = 7e-6
CODA_MAX_PASSES = 1000
CODA_CLUSTER_FACTOR = 1.5
# arcs of every timed graph, as the link-communities timing rows record them (`runs/c20/timing_linkcomm*.json`)
CODA_LADDER_ARCS = (13_496, 26_688, 67_251, 133_976, 268_461, 673_759)
CODA_SIZE_ARCS = {100_000: 1_347_606, 200_000: 2_689_924, 500_000: 6_727_946}
CODA_DENSITY_ARCS = {10: (89_917, 451_105), 30: (256_294, 1_289_707), 60: (476_550, 2_394_570)}
# --mem-per-cpu per rung: the networkx graph the script loads dominates
CODA_MEMORY = {'ladder': '4G', '100k': '4G', '200k': '6G', '500k': '12G', 'k10': '4G', 'k30': '6G', 'k60': '8G'}


def _coda_bound(arcs: tuple[int, ...] | list[int], seeds: int = 3) -> float:
    """Return the hours a CoDA timing job can take at most: every call at the pass cap, on a cluster core."""
    return sum(arcs) * seeds * CODA_MAX_PASSES * CODA_SECONDS_PER_ARC_PASS * CODA_CLUSTER_FACTOR / 3600


def _coda_job(out: str, bound: float, mem: str, args: list[str]) -> tuple[str, float, str]:
    """Return a job whose `bound` is already an upper bound, estimated at the bound less `walltime`'s headroom."""
    return out, bound / HEADROOM, _line(bound / HEADROOM, mem, 'scripts/eval_timing.py', args)


def c24_timing_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for CoDA's timing cells, every one in the `shared` partition."""
    out = 'runs/c24/timing_coda.json'
    bound = _coda_bound(CODA_LADDER_ARCS)
    jobs = [_coda_job(out, bound, CODA_MEMORY['ladder'], ['--methods', 'CoDA', '--resume', '--out', out])]
    for size in TIMING_SIZES:
        out = f'runs/c24/timing_coda_{size // 1000}k.json'
        bound = _coda_bound([CODA_SIZE_ARCS[size]])
        args = [
            '--large',
            '--prefix',
            'scale_',
            '--sizes',
            str(size),
            '--methods',
            'CoDA',
            '--seeds',
            '42',
            '43',
            '44',
            '--timeout',
            str(FAMILY_CALL_LIMIT),
            '--resume',
            '--out',
            out,
        ]
        jobs.append(_coda_job(out, bound, CODA_MEMORY[f'{size // 1000}k'], args))
    for degree in TIMING_DENSITY:
        out = f'runs/c24/timing_coda_k{degree}.json'
        bound = _coda_bound(CODA_DENSITY_ARCS[degree])
        args = [
            '--large',
            '--prefix',
            f'scale_k{degree}_',
            '--sizes',
            '10000',
            '50000',
            '--methods',
            'CoDA',
            '--timeout',
            str(FAMILY_CALL_LIMIT),
            '--resume',
            '--out',
            out,
        ]
        jobs.append(_coda_job(out, bound, CODA_MEMORY[f'k{degree}'], args))
    return jobs


# Infomap on the ladders CoDA is timed on, in the same layout, at its documented defaults
INFOMAP_SECONDS_PER_ARC = 2e-5


# Rosvall and Bergstrom's walk
INFOMAP_PUBLISHED_WALK = {'to_nodes': True, 'recorded_teleportation': True}


def _infomap_timing_jobs(out_dir: str, settings: dict[str, Any] | None = None) -> list[tuple[str, float, str]]:
    """Return Infomap's timing cells on the ladders CoDA is timed on, written under `out_dir`, at optional settings."""

    def hours(arcs: tuple[int, ...] | list[int], seeds: int = 3) -> float:
        return sum(arcs) * seeds * INFOMAP_SECONDS_PER_ARC / 3600

    override = ['--settings', "'" + json.dumps(settings, separators=(',', ':')) + "'"] if settings else []
    out = f'{out_dir}/timing_infomap.json'
    jobs = [
        (
            out,
            hours(CODA_LADDER_ARCS),
            _line(
                hours(CODA_LADDER_ARCS),
                CODA_MEMORY['ladder'],
                'scripts/eval_timing.py',
                ['--methods', 'Infomap', *override, '--resume', '--out', out],
            ),
        ),
    ]
    for size in TIMING_SIZES:
        out = f'{out_dir}/timing_infomap_{size // 1000}k.json'
        estimate = hours([CODA_SIZE_ARCS[size]])
        args = [
            '--large',
            '--prefix',
            'scale_',
            '--sizes',
            str(size),
            '--methods',
            'Infomap',
            *override,
            '--seeds',
            '42',
            '43',
            '44',
            '--timeout',
            str(FAMILY_CALL_LIMIT),
            '--resume',
            '--out',
            out,
        ]
        jobs.append((out, estimate, _line(estimate, CODA_MEMORY[f'{size // 1000}k'], 'scripts/eval_timing.py', args)))
    for degree in TIMING_DENSITY:
        out = f'{out_dir}/timing_infomap_k{degree}.json'
        estimate = hours(CODA_DENSITY_ARCS[degree])
        args = [
            '--large',
            '--prefix',
            f'scale_k{degree}_',
            '--sizes',
            '10000',
            '50000',
            '--methods',
            'Infomap',
            *override,
            '--timeout',
            str(FAMILY_CALL_LIMIT),
            '--resume',
            '--out',
            out,
        ]
        jobs.append((out, estimate, _line(estimate, CODA_MEMORY[f'k{degree}'], 'scripts/eval_timing.py', args)))
    return jobs


def c29_timing_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for Infomap's timing cells, in the `shared` partition."""
    return _infomap_timing_jobs('runs/c29')


def c34_timing_jobs() -> list[tuple[str, float, str]]:
    """Return :func:`c29_timing_jobs`' cells with the published walk, into `runs/c34`, so the defaults' files stay."""
    return _infomap_timing_jobs('runs/c34', INFOMAP_PUBLISHED_WALK)


# ego-splitting and OSLOM timed on the ladder's 50,000-node graph at the settings the matched protocol selects most
# often on the 50,000-node suite
L58_CELLS: tuple[tuple[str, str, dict[str, Any], float, str], ...] = (
    (
        'ego-splitting',
        'ego_leiden_f10_r150',
        {'local': 'leiden', 'min_community_size': 10, 'resolution': 150},
        0.6,
        '4G',
    ),
    (
        'ego-splitting',
        'ego_leiden_f10_r125',
        {'local': 'leiden', 'min_community_size': 10, 'resolution': 125},
        0.6,
        '4G',
    ),
    ('ego-splitting', 'ego_leiden_f10_r75', {'local': 'leiden', 'min_community_size': 10, 'resolution': 75}, 0.6, '4G'),
    (
        'ego-splitting',
        'ego_components_f10_r25',
        {'local': 'components', 'min_community_size': 10, 'resolution': 25},
        0.3,
        '4G',
    ),
    ('OSLOM', 'oslom_t02_cp07', {'threshold': 0.2, 'coverage': 0.7}, 5.0, '8G'),
)


def l58_timing_jobs() -> list[tuple[str, float, str]]:
    """Return (out path, estimated hours, sbatch line) for :data:`L58_CELLS`, three seeds each, in `shared`."""
    jobs = []
    for method, slug, settings, estimate, mem in L58_CELLS:
        out = f'runs/l58/timing_{slug}.json'
        quoted = f"'{method}'" if ' ' in method else method
        override = "'" + json.dumps(settings, separators=(',', ':')) + "'"
        args = [
            '--sizes',
            '50000',
            '--methods',
            quoted,
            '--settings',
            override,
            '--timeout',
            str(FAMILY_CALL_LIMIT),
            '--resume',
            '--out',
            out,
        ]
        jobs.append((out, estimate, _line(estimate, mem, 'scripts/eval_timing.py', args)))
    return jobs


def write(name: str, jobs: list[tuple[str, float, str]], out_dir: Path, preamble: list[str] | None = None) -> Path:
    """Write one submission script: its commands, one job a line, and no comments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    lines = [
        '#!/bin/bash',
        'set -euo pipefail',
        'mkdir -p logs runs/c3 runs/c6 runs/c10_undir runs/c11_undir runs/c14 runs/c15 runs/c15cal',
        *(preamble or []),
        '',
        *(line for _, _, line in jobs),
    ]
    path.write_text('\n'.join(lines) + '\n')
    return path


def main() -> int:
    """Write both submission scripts and report their size."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()
    for name, jobs in (
        ('SUBMIT_realdata_arms.sh', c3_jobs()),
        ('SUBMIT_hub_depth.sh', c6_jobs()),
        ('SUBMIT_werw_replication.sh', c10_jobs()),
        ('SUBMIT_mall_enron.sh', c11_jobs()),
        ('SUBMIT_large_ladders.sh', c14_jobs()),
        ('SUBMIT_timing_ladder.sh', c15_jobs()),
        ('SUBMIT_timing_calibration.sh', c15_calibration_jobs()),
        ('SUBMIT_timing_families.sh', c20_timing_jobs()),
        ('SUBMIT_timing_coda.sh', c24_timing_jobs()),
        ('SUBMIT_timing_infomap.sh', c29_timing_jobs()),
        ('SUBMIT_timing_infomap_walk.sh', c34_timing_jobs()),
        ('SUBMIT_timing_selected.sh', l58_timing_jobs()),
    ):
        preamble = {
            'SUBMIT_timing_families.sh': ['mkdir -p runs/c20'],
            'SUBMIT_timing_coda.sh': ['mkdir -p runs/c24'],
            'SUBMIT_timing_infomap.sh': ['mkdir -p runs/c29'],
            'SUBMIT_timing_infomap_walk.sh': ['mkdir -p runs/c34'],
            'SUBMIT_timing_selected.sh': ['mkdir -p runs/l58'],
        }.get(name)
        if name == 'SUBMIT_mall_enron.sh':
            from coverchecks.datasets import EMAIL_ENRON_SNAP, EMAIL_ENRON_SNAP_URL  # noqa: PLC0415

            path = Path('data') / EMAIL_ENRON_SNAP
            preamble = [f'[ -f {path} ] || {{ mkdir -p {path.parent} && curl -L -o {path} {EMAIL_ENRON_SNAP_URL}; }}']
        path = write(name, jobs, args.out_dir, preamble)
        longest = max(hours for _, hours, _ in jobs)
        print(
            f'{path}: {len(jobs)} jobs, ~{sum(h for _, h, _ in jobs):.0f} core-hours, '
            f'longest ~{longest:.1f} h -> {" ".join(walltime(longest)).strip()}',
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
