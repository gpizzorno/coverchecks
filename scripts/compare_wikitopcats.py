#!/usr/bin/env python3
"""Score OSLOM and SLPA on the wiki-topcats subsamples, and re-score OSLOM under a size floor.

python scripts/compare_wikitopcats.py [--out runs/wikitopcats_comparison.json]
python scripts/compare_wikitopcats.py --corpus email-eu-core   # -> runs/email_eu_comparison.json

"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

from coverchecks.cover_store import cover_file, prefetch
from coverchecks.datasets import load_dataset, load_ground_truth
from coverchecks.diagnostics import DEBRIS_SIZE
from coverchecks.scoring import _score_against_reference

# the five subsamples
SUBSAMPLES = ('sub00', 'sub01', 'sub02', 'sub03', 'sub04')

# the columns that identify a setting within each method's sweep
SETTING_KEYS: dict[str, tuple[str, ...]] = {
    'SLPA': (
        'threshold',
        'max_iterations',
        'min_community_size',
        'max_community_size',
        'target_size_range',
        'use_dlpa_weights',
    ),
    'OSLOM': ('threshold', 'coverage'),
}

# per corpus: the graphs, the location of each method's sweep, the ground-truth name of each graph,
# and the path of the summary
CORPORA: dict[str, dict[str, Any]] = {
    'wikitopcats': {
        'stems': SUBSAMPLES,
        'sources': {'SLPA': 'runs/wtc_{stem}/results.csv', 'OSLOM': 'runs/oslom_wt_{stem}/results.csv'},
        'truth': 'wikitopcats:{stem}',
        'out': Path('runs/wikitopcats_comparison.json'),
    },
    'email-eu-core': {
        'stems': ('email_eu_core',),
        'sources': {'SLPA': 'runs/eu_slpa/results.csv', 'OSLOM': 'runs/eu_oslom/results.csv'},
        'truth': 'email-eu-core',
        'out': Path('runs/email_eu_comparison.json'),
    },
}

# the transfer sweeps (`scripts/make_battery_configs.py --campaign realdata-transfer`)
C7_SWEEPS: dict[str, tuple[str, tuple[str, ...]]] = {
    'OSLOM': ('runs/rtrans_oslom_{stem}/results.csv', ('threshold', 'coverage', 'runs', 'higher_runs')),
    'SLPA (size shaping off)': (
        'runs/rtrans_slparaw_{stem}/results.csv',
        ('threshold', 'max_iterations', 'use_dlpa_weights'),
    ),
    'Leiden': ('runs/rtrans_leiden_{stem}/results.csv', ('resolution',)),
    'ego-splitting': ('runs/rtrans_egosplit_{stem}/results.csv', ('local', 'min_community_size', 'resolution')),
    'CD-DAWN': ('runs/rtrans_cddawn_{stem}/results.csv', ('rho0', 'theta0')),
}
# the two families' sweeps on the same graphs (`--campaign realdata-families`)
C20_SWEEPS: dict[str, tuple[str, tuple[str, ...]]] = {
    'CPMd': ('runs/rfam_cpmd_{stem}/results.csv', ('k', 'k_rule')),
    'link communities': ('runs/rfam_linkcomm_{stem}/results.csv', ('cut', 'factor', 'dirweight')),
    # the grid of K = n / divisor and the fixed default K = 100, five seeds a setting
    'CoDA': ('runs/rcoda_coda_{stem}/results.csv', ('k_rule', 'divisor', 'k')),
    # Infomap, the second partition baseline, over its Markov-time x trials grid, five seeds a setting, with the
    # published walk (`rinfn_`); the `rinf_` sweeps ran the package's defaults
    'Infomap': ('runs/rinfn_infomap_{stem}/results.csv', ('markov_time', 'num_trials')),
    # the degree-corrected SBM, the flat and the nested fit, five seeds a setting
    'DC-SBM': ('runs/rdcs_dcsbm_{stem}/results.csv', ('model',)),
}
C7_STEMS = {'wikitopcats': tuple(f'wikitopcats_{sub}' for sub in SUBSAMPLES), 'email-eu-core': ('email_eu_core',)}
# the same methods' sweeps on the undirected projection of the same graphs (`--campaign realdata-undirected`, prefix `rund_`)
C28_SWEEPS: dict[str, tuple[str, tuple[str, ...]]] = {
    label: (f'runs/rund_{slug}_{{stem}}/results.csv', {**C7_SWEEPS, **C20_SWEEPS}[label][1])
    for label, slug in (
        ('OSLOM', 'oslom'),
        ('SLPA (size shaping off)', 'slparaw'),
        ('Leiden', 'leiden'),
        ('ego-splitting', 'egosplit'),
        ('CD-DAWN', 'cddawn'),
        ('CPMd', 'cpmd'),
        ('link communities', 'linkcomm'),
        ('CoDA', 'coda'),
    )
}

# the continuation sweeps on the same graphs (`--campaign realdata-extended`, prefix `rext_`)
C33_SWEEPS: dict[str, tuple[str, ...]] = {
    'OSLOM': ('runs/rext_oslom_{stem}/results.csv', 'runs/rext_oslomc_{stem}/results.csv'),
    'SLPA (size shaping off)': ('runs/rext_slparaw_{stem}/results.csv',),
    'Leiden': ('runs/rext_leiden_{stem}/results.csv',),
    'ego-splitting': ('runs/rext_egosplit_{stem}/results.csv',),
    'CD-DAWN': ('runs/rext_cddawn_{stem}/results.csv', 'runs/rext_cddawnr_{stem}/results.csv'),
}
# the same on the undirected projection (`--campaign realdata-undirected-extended`, prefix `rundx_`)
C33_UNDIRECTED_SWEEPS: dict[str, tuple[str, ...]] = {
    label: tuple(pattern.replace('runs/rext_', 'runs/rundx_') for pattern in patterns)
    for label, patterns in C33_SWEEPS.items()
}

# OSLOM's threshold below its pooled grid's lowest on the directed graphs (`--campaign realdata-oslom-threshold`, prefix `rthr_`)
C36_SWEEPS: dict[str, tuple[str, ...]] = {'OSLOM': ('runs/rthr_oslomt_{stem}/results.csv',)}
# the same on the undirected projection (`--campaign realdata-undirected-oslom-threshold`, prefix `rundt_`)
C37_UNDIRECTED_SWEEPS: dict[str, tuple[str, ...]] = {'OSLOM': ('runs/rundt_oslomt_{stem}/results.csv',)}

# the 20 further subsamples, `ext00` to `ext19` (`scripts/build_wikitopcats.py --n 5 --extend 20`)
# directed (`rsx_`) and projected (`rsxu_`)
FURTHER_SUBSAMPLES = tuple(f'wikitopcats_ext{i:02d}' for i in range(20))
_SLUGS = {
    'OSLOM': 'oslom',
    'SLPA (size shaping off)': 'slparaw',
    'Leiden': 'leiden',
    'ego-splitting': 'egosplit',
    'CD-DAWN': 'cddawn',
    'CPMd': 'cpmd',
    'link communities': 'linkcomm',
    'CoDA': 'coda',
    'Infomap': 'infomap',
    'DC-SBM': 'dcsbm',
}
# each method's one sweep on a further subsample, directed and projected
C39_SWEEPS: dict[str, str] = {label: f'runs/rsx_{slug}_{{stem}}/results.csv' for label, slug in _SLUGS.items()}
C40_SWEEPS: dict[str, str] = {label: f'runs/rsxu_{_SLUGS[label]}_{{stem}}/results.csv' for label in C28_SWEEPS}


def further_sweeps(corpus: str, sweeps: dict[str, str]) -> dict[str, str]:
    """Return the further subsamples' sweeps once all are under `runs/`, or nothing while none is (wiki-topcats only).

    Raises:
        FileNotFoundError: if some of the sweeps are present and others are not.

    """
    if corpus != 'wikitopcats':
        return {}
    paths = [Path(pattern.format(stem=stem)) for pattern in sweeps.values() for stem in FURTHER_SUBSAMPLES]
    missing = [path for path in paths if not path.exists()]
    if len(missing) == len(paths):
        return {}
    if missing:
        msg = (
            f'{len(missing)} of {len(paths)} sweeps on the further subsamples are missing (first: {missing[0]}). '
            'Collect them all, or none is pooled'
        )
        raise FileNotFoundError(msg)
    return sweeps


# minimum community size to keep when re-scoring
FLOORS = (1, 5, 20, 50)

# accuracy columns
METRICS = {'gt_f1_mean': 'f1', 'gt_omega_mean': 'omega', 'gt_onmi_mean': 'onmi'}


def _read(path: Path) -> list[dict[str, Any]]:
    """Read one sweep's `results.csv`, or report the missing sweep."""
    if not path.exists():
        msg = f'{path} not found. The transfer sweeps must be present under runs/'
        raise FileNotFoundError(msg)
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _setting_table(
    pattern: str,
    keys: tuple[str, ...],
    stems: tuple[str, ...],
    extra: tuple[str, ...] = (),
    further: str | None = None,
) -> dict[tuple, dict[str, dict[str, Any]]]:
    """Read one method's sweeps into setting -> graph -> row, pooling the sweeps that continue its grid (`extra`).

    Raises:
        ValueError: if two pooled sweeps hold one setting on one graph. A continuation runs only settings missing
            from the continued sweep, so a setting met twice means the wrong sweeps were pooled.

    """
    table: dict[tuple, dict[str, dict[str, Any]]] = defaultdict(dict)
    origin: dict[tuple[tuple, str], str] = {}
    for stem in stems:
        for source in (further,) if further is not None and stem in FURTHER_SUBSAMPLES else (pattern, *extra):
            for row in _read(Path(source.format(stem=stem))):
                setting = tuple(row[key] for key in keys)
                if origin.setdefault((setting, stem), source) != source:
                    msg = (
                        f'setting {dict(zip(keys, setting, strict=True))} of {stem} is in both '
                        f'{origin[setting, stem].format(stem=stem)} and {source.format(stem=stem)}'
                    )
                    raise ValueError(msg)
                table[setting][stem] = row
    return table


def extension_sweeps(corpus: str, sweeps: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Return a campaign's continuation sweeps for a corpus once all are under `runs/`, or nothing while none is.

    Raises:
        FileNotFoundError: if some of the campaign's sweeps on the corpus are present and others are not.

    """
    paths = [
        Path(pattern.format(stem=stem))
        for patterns in sweeps.values()
        for pattern in patterns
        for stem in C7_STEMS[corpus]
    ]
    missing = [path for path in paths if not path.exists()]
    if len(missing) == len(paths):
        return {}
    if missing:
        msg = (
            f'{len(missing)} of {len(paths)} continuation sweeps are missing on {corpus} '
            f'(first: {missing[0]}). Collect them all, or none is pooled'
        )
        raise FileNotFoundError(msg)
    return sweeps


def heldout_by_graph(
    table: dict[tuple, dict[str, dict[str, Any]]],
    column: str,
    stems: tuple[str, ...],
    related: dict[str, set[str]] | None = None,
) -> dict[str, float]:
    """Return each graph's held-out score, the scores averaged by :func:`heldout` (empty with fewer than two graphs).

    `related` lists, for a graph, the graphs left out of choosing its setting besides itself (those sharing articles
    with it).
    """
    if len(stems) < 2:  # noqa: PLR2004
        return {}
    complete = {setting: rows for setting, rows in table.items() if all(s in rows for s in stems)}
    scores = {}
    for held in stems:
        train = [s for s in stems if s != held and s not in (related or {}).get(held, ())]
        chosen = min(
            complete,
            key=lambda setting: (-statistics.fmean(float(complete[setting][s][column]) for s in train), setting),
        )
        scores[held] = float(complete[chosen][held][column])
    return scores


def heldout(table: dict[tuple, dict[str, dict[str, Any]]], column: str, stems: tuple[str, ...]) -> float | None:
    """Choose the setting on every graph but one, score it on that one, and average the rotations.

    Returns:
        The mean held-out score, or None with fewer than two graphs (a single graph has nothing to
        choose on).

    """
    scores = heldout_by_graph(table, column, stems)
    return statistics.fmean(scores.values()) if scores else None


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def grid_edges(
    table: dict[tuple, dict[str, dict[str, Any]]],
    keys: tuple[str, ...],
    column: str,
    stems: tuple[str, ...],
) -> dict[str, Any]:
    """Return one index's selection and, for each numeric parameter on which it sits at an edge, the last step."""
    score = {
        setting: statistics.fmean(float(rows[stem][column]) for stem in stems)
        for setting, rows in table.items()
        if all(stem in rows for stem in stems)
    }
    best = max(score, key=lambda setting: (score[setting], setting))
    edges = []
    for axis, key in enumerate(keys):
        values = sorted(cast('set[float]', {_number(setting[axis]) for setting in score} - {None}))
        here = _number(best[axis])
        if here is None or len(values) < 2 or here not in (values[0], values[-1]):  # noqa: PLR2004
            continue
        profile = {
            _number(setting[axis]): value
            for setting, value in score.items()
            if all(setting[other] == best[other] for other in range(len(keys)) if other != axis)
        }
        ordered = sorted(profile)  # ty: ignore[invalid-argument-type]
        if len(ordered) < 2:  # noqa: PLR2004
            continue
        top = here == values[-1]
        step = profile[ordered[-1]] - profile[ordered[-2]] if top else profile[ordered[0]] - profile[ordered[1]]
        edges.append(
            {
                'parameter': key,
                'side': 'top' if top else 'bottom',
                'value': here,
                'levels': len(values),
                'last_step': step,
            },
        )
    return {'setting': dict(zip(keys, best, strict=True)), 'edges': edges}


def _grid_summary(  # noqa: PLR0913
    method: str,
    corpus: str = 'wikitopcats',
    *,
    source: tuple[str, tuple[str, ...]] | None = None,
    stems: tuple[str, ...] | None = None,
    extra: tuple[str, ...] = (),
    further: str | None = None,
) -> dict[str, Any]:
    """Average each setting over the corpus's graphs, then report its best, median, and held-out.

    Arguments:
        method: a key of :data:`SETTING_KEYS`, or a label when `source` is given.
        corpus: a key of :data:`CORPORA`.
        source: the sweep pattern and setting keys, when not the corpus's own (:data:`C7_SWEEPS`).
        stems: the graphs, when not the corpus's own.
        extra: the sweeps that continue the method's grid, pooled with `source` (:data:`C33_SWEEPS`).
        further: the method's one sweep on a further subsample (:data:`C39_SWEEPS`, :data:`C40_SWEEPS`).

    Returns:
        `settings`, `graphs`, and `best`/`median`/`heldout` per metric (`heldout` is None for a
        corpus of one graph).

    """
    spec = CORPORA[corpus]
    pattern, keys = source or (spec['sources'][method], SETTING_KEYS[method])
    stems = stems or spec['stems']
    table = _setting_table(pattern, keys, stems, extra, further)
    by_setting = {setting: list(rows.values()) for setting, rows in table.items()}

    summary: dict[str, Any] = {
        'settings': len(by_setting),
        'graphs': len(stems),
        'best': {},
        'median': {},
    }
    for column, metric in METRICS.items():
        # each metric takes its own best setting
        averaged = [sum(float(row[column]) for row in rows) / len(rows) for rows in by_setting.values()]
        summary['best'][metric] = max(averaged)
        summary['median'][metric] = statistics.median(averaged)
    summary['k_median'] = statistics.median(
        sum(float(row['detected_n_communities']) for row in rows) / len(rows) for rows in by_setting.values()
    )
    summary['heldout'] = {metric: heldout(table, column, stems) for column, metric in METRICS.items()}
    summary['selected'] = {metric: grid_edges(table, keys, column, stems) for column, metric in METRICS.items()}
    # each graph's score at the setting selected over the corpus and under held-out selection
    summary['per_graph'] = {}
    for column, metric in METRICS.items():
        chosen = tuple(summary['selected'][metric]['setting'][key] for key in keys)
        summary['per_graph'][metric] = {
            'at_selected': {stem: float(table[chosen][stem][column]) for stem in stems},
            'heldout': heldout_by_graph(table, column, stems),
        }
    return summary


def c7_summary(corpus: str, *, pool: bool = True) -> dict[str, Any] | None:
    """Summarize every :data:`C7_SWEEPS` sweep on a corpus, or None until they are all under `runs/`."""
    stems = C7_STEMS[corpus]
    if not all(Path(pattern.format(stem=stem)).exists() for pattern, _ in C7_SWEEPS.values() for stem in stems):
        return None
    # the 20 further subsamples
    further = further_sweeps(corpus, C39_SWEEPS) if pool else {}
    pooled = (*stems, *FURTHER_SUBSAMPLES) if further else stems
    # the continuations
    extension = extension_sweeps(corpus, C33_SWEEPS)
    # `C36_SWEEPS` continues one method below the continued grid
    lower = extension_sweeps(corpus, C36_SWEEPS)
    if lower and not extension:
        msg = f"the rthr_ sweeps are under runs/ on {corpus} but the rext_ sweeps are not. rthr_ continues rext_'s grid"
        raise FileNotFoundError(msg)
    extension = {label: (*patterns, *lower.get(label, ())) for label, patterns in extension.items()}
    methods = {
        label: _grid_summary(
            label,
            corpus,
            source=source,
            stems=pooled,
            extra=extension.get(label, ()),
            further=further.get(label),
        )
        for label, source in C7_SWEEPS.items()
    }
    for label, source in C20_SWEEPS.items():
        present = [Path(source[0].format(stem=stem)).exists() for stem in stems]
        if all(present):
            methods[label] = _grid_summary(label, corpus, source=source, stems=pooled, further=further.get(label))
        elif any(present):
            msg = f'{label} has sweeps on {sum(present)} of {len(stems)} {corpus} graphs. Collect them all'
            raise FileNotFoundError(msg)
    oslom = _setting_table(*C7_SWEEPS['OSLOM'], pooled, extension.get('OSLOM', ()), further.get('OSLOM'))
    by_depth: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for runs, higher in sorted({(int(s[2]), int(s[3])) for s in oslom}):
        means = {
            column: [
                statistics.fmean(float(row[column]) for row in rows.values())
                for setting, rows in oslom.items()
                if (int(setting[2]), int(setting[3])) == (runs, higher)
            ]
            for column in METRICS
        }
        for column, metric in METRICS.items():
            # `mean` over the depth's settings is the reading used by the parameter spreads
            by_depth[f'{runs}/{higher}'][metric] = {
                'best': max(means[column]),
                'median': statistics.median(means[column]),
                'mean': statistics.fmean(means[column]),
            }
    methods['OSLOM']['by_depth'] = dict(by_depth)
    return methods


def undirected_summary(corpus: str) -> dict[str, Any] | None:
    """Summarize every :data:`C28_SWEEPS` sweep on a corpus's undirected projection, or None until any is under `runs/`.

    Raises:
        FileNotFoundError: if some of the corpus's projected sweeps are present and others are not.

    """
    stems = C7_STEMS[corpus]
    present = {
        label: [Path(pattern.format(stem=stem)).exists() for stem in stems]
        for label, (pattern, _) in C28_SWEEPS.items()
    }
    if not any(any(flags) for flags in present.values()):
        return None
    partial = sorted(label for label, flags in present.items() if not all(flags))
    if partial:
        msg = f'projected sweeps of {", ".join(partial)} are missing on some {corpus} graphs. Collect them all'
        raise FileNotFoundError(msg)
    extension = extension_sweeps(corpus, C33_UNDIRECTED_SWEEPS)
    # `C37_UNDIRECTED_SWEEPS` continues OSLOM below the continued grid on the projection
    lower = extension_sweeps(corpus, C37_UNDIRECTED_SWEEPS)
    if lower and not extension:
        msg = f"the rundt_ sweeps are under runs/ on {corpus} but the rundx_ sweeps are not. rundt_ continues rundx_'s grid"
        raise FileNotFoundError(msg)
    extension = {label: (*patterns, *lower.get(label, ())) for label, patterns in extension.items()}
    # the projections of the 20 further subsamples
    further = further_sweeps(corpus, C40_SWEEPS)
    pooled = (*stems, *FURTHER_SUBSAMPLES) if further else stems
    return {
        label: _grid_summary(
            label,
            corpus,
            source=source,
            stems=pooled,
            extra=extension.get(label, ()),
            further=further.get(label),
        )
        for label, source in C28_SWEEPS.items()
    }


# two subsamples sharing more articles than this are treated as related by :func:`shared_article_readings`
SHARED_ARTICLES = 4


def shared_article_readings(limit: int = SHARED_ARTICLES, *, projected: bool = False) -> dict[str, Any]:
    """Read the pooled wiki-topcats comparison two further ways that allow for subsamples sharing articles."""
    screen = json.loads(Path('runs/wikitopcats_screen.json').read_text())
    order = tuple(f'wikitopcats_{s["stem"]}' for s in screen['subsamples'])
    stems = (*C7_STEMS['wikitopcats'], *FURTHER_SUBSAMPLES)
    if set(order) != set(stems):
        msg = 'runs/wikitopcats_screen.json does not record the 25 subsamples. Re-run scripts/record_wikitopcats_screen.py'
        raise ValueError(msg)
    related: dict[str, set[str]] = defaultdict(set)
    for pair, count in screen['shared_articles'].items():
        first, second = (f'wikitopcats_{stem}' for stem in pair.split('-'))
        if count > limit:
            related[first].add(second)
            related[second].add(first)
    kept: list[str] = []
    for stem in order:
        if not related[stem] & set(kept):
            kept.append(stem)
    extension = extension_sweeps('wikitopcats', C33_UNDIRECTED_SWEEPS if projected else C33_SWEEPS)
    lower = extension_sweeps('wikitopcats', C37_UNDIRECTED_SWEEPS if projected else C36_SWEEPS)
    sweeps = C28_SWEEPS if projected else {**C7_SWEEPS, **C20_SWEEPS}
    further = C40_SWEEPS if projected else C39_SWEEPS
    methods = {}
    for label, (pattern, keys) in sweeps.items():
        extra = (*extension.get(label, ()), *lower.get(label, ()))
        table = _setting_table(pattern, keys, stems, extra, further[label])
        complete = [rows for rows in table.values() if all(stem in rows for stem in stems)]
        methods[label] = {
            'blocked_heldout': {
                metric: statistics.fmean(heldout_by_graph(table, column, stems, related).values())
                for column, metric in METRICS.items()
            },
            'kept_best': {
                metric: max(statistics.fmean(float(rows[stem][column]) for stem in kept) for rows in complete)
                for column, metric in METRICS.items()
            },
            'kept_heldout': {metric: heldout(table, column, tuple(kept)) for column, metric in METRICS.items()},
        }
    counts = list(screen['shared_articles'].values())
    largest = max(screen['shared_articles'], key=screen['shared_articles'].get)
    sizes = {s['stem']: s['articles'] for s in screen['subsamples']}
    return {
        'limit': limit,
        'pairs': len(counts),
        'pairs_over_limit': sum(count > limit for count in counts),
        'largest': {
            'pair': largest.split('-'),
            'articles': max(counts),
            'share_of_smaller_pct': 100 * max(counts) / min(sizes[stem] for stem in largest.split('-')),
        },
        'kept': [stem.removeprefix('wikitopcats_') for stem in kept],
        'methods': methods,
    }


def _as_cover(node_to_labels: dict[str, list[int]], cast: type, floor: int) -> dict[int, list[Any]]:
    """Invert a node-to-labels mapping into a cover, keeping communities of at least `floor`.

    Arguments:
        node_to_labels: node id -> the community labels it holds, stored by the sweep engine.
        cast: the graph's node type.
        floor: smallest community to keep.

    Returns:
        Community label -> members.

    """
    communities: dict[int, list[Any]] = defaultdict(list)
    for node, labels in node_to_labels.items():
        for label in labels:
            communities[label].append(cast(node))
    return {label: members for label, members in communities.items() if len(members) >= floor}


def _debris_pct(cover: dict[int, list[Any]]) -> float:
    """Share of communities with at most `DEBRIS_SIZE` members."""
    sizes = [len(members) for members in cover.values()]
    return 100.0 * sum(1 for size in sizes if size <= DEBRIS_SIZE) / len(sizes) if sizes else 0.0


def oslom_debris(stem: str) -> dict[str, Any]:
    """Return OSLOM's debris fraction on one subsample at every control setting, and the selected setting.

    Returns:
        `selected` (the source setting of the floor curve's covers: best `gt_omega_mean` on this graph) and
        `by_setting` (combination id -> mean debris over seeds, with its threshold and coverage).

    """
    run_dir = Path(f'runs/oslom_wt_{stem}')
    rows = _read(run_dir / 'results.csv')
    best = max(rows, key=lambda row: float(row['gt_omega_mean']))
    by_setting = {}
    for row in rows:
        seeds = json.loads(cover_file(run_dir, row['combination_id']).read_text())
        seeds = seeds if isinstance(seeds, list) else [seeds]
        debris = [_debris_pct(_as_cover(seed, str, 1)) for seed in seeds]
        by_setting[row['combination_id']] = {
            'threshold': float(row['threshold']),
            'coverage': float(row['coverage']),
            'debris_pct': sum(debris) / len(debris),
            'k': float(row['detected_n_communities']),
        }
    return {
        'selected': {
            'combination_id': best['combination_id'],
            'threshold': float(best['threshold']),
            'coverage': float(best['coverage']),
        },
        'by_setting': by_setting,
    }


def _floor_curve(stem: str) -> list[dict[str, Any]]:
    """Re-score one graph's selected OSLOM cover at each floor, averaged over its seeds.

    Arguments:
        stem: a subsample name.

    Returns:
        One record per floor: `k` and the three accuracy metrics.

    """
    truth = load_ground_truth(f'wikitopcats:{stem}', 'data')
    if truth is None:
        msg = f'no ground truth for wikitopcats:{stem}'
        raise ValueError(msg)
    nodes = sorted(load_dataset(f'wikitopcats:{stem}', 'data').nodes())
    cast = type(nodes[0])

    run_dir = Path(f'runs/oslom_wt_{stem}')
    rows = _read(run_dir / 'results.csv')
    best = max(rows, key=lambda row: float(row['gt_omega_mean']))
    seeds = json.loads(cover_file(run_dir, best['combination_id']).read_text())
    if not isinstance(seeds, list):
        seeds = [seeds]

    curve = []
    for floor in FLOORS:
        covers = [_as_cover(seed, cast, floor) for seed in seeds]
        scored = [_score_against_reference(cover, truth, nodes) for cover in covers]
        curve.append(
            {
                'floor': floor,
                'seeds': len(covers),
                'k': sum(len(cover) for cover in covers) / len(covers),
                'avg_size': sum(sum(len(m) for m in cover.values()) / max(len(cover), 1) for cover in covers)
                / len(covers),
                'debris_pct': sum(_debris_pct(cover) for cover in covers) / len(covers),
                **{metric: sum(s[metric] for s in scored) / len(scored) for metric in ('f1', 'omega', 'onmi')},
            },
        )
    return curve


def main() -> int:
    """Summarize both methods on the subsamples and write the records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=sorted(CORPORA), default='wikitopcats')
    parser.add_argument('--out', type=Path, default=None, help="default: the corpus's own file under runs/")
    args = parser.parse_args()
    spec = CORPORA[args.corpus]
    args.out = args.out or spec['out']

    if args.corpus != 'wikitopcats':
        return _summarise_only(args.corpus, spec, args.out)

    planted = {}
    for stem in SUBSAMPLES:
        truth = load_ground_truth(f'wikitopcats:{stem}', 'data')
        planted[stem] = len(truth) if truth else 0

    prefetch(Path(f'runs/oslom_wt_{stem}') for stem in SUBSAMPLES)  # from the cover archives
    floors: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for stem in SUBSAMPLES:
        for record in _floor_curve(stem):
            floors[record['floor']].append(record)
        print(f'  {stem}: floor curve done', flush=True)

    # the reference's community count on every graph
    pooled_planted = dict(planted)
    if further_sweeps('wikitopcats', C39_SWEEPS):
        for stem in (s.removeprefix('wikitopcats_') for s in FURTHER_SUBSAMPLES):
            truth = load_ground_truth(f'wikitopcats:{stem}', 'data')
            pooled_planted[stem] = len(truth) if truth else 0
    payload = {
        'protocol': 'mean over seeds, mean over graphs, then best and median over settings',
        'graphs': len(SUBSAMPLES),
        'planted_k': planted,
        'c7_planted_k': pooled_planted,
        'methods': {method: _grid_summary(method) for method in SETTING_KEYS},
        **({} if (c7 := c7_summary('wikitopcats')) is None else {'c7_methods': c7}),
        **(
            {'c7_methods_five': c7_summary('wikitopcats', pool=False), 'c7_shared_articles': shared_article_readings()}
            if further_sweeps('wikitopcats', C39_SWEEPS)
            else {}
        ),
        **({} if (und := undirected_summary('wikitopcats')) is None else {'undirected_methods': und}),
        **(
            {'undirected_shared_articles': shared_article_readings(projected=True)}
            if further_sweeps('wikitopcats', C40_SWEEPS)
            else {}
        ),
        'oslom_debris': {stem: oslom_debris(stem) for stem in SUBSAMPLES},
        'floors': [
            {
                'floor': floor,
                **{
                    field: sum(r[field] for r in records) / len(records)
                    for field in ('k', 'avg_size', 'f1', 'omega', 'onmi', 'debris_pct')
                },
            }
            for floor, records in sorted(floors.items())
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + '\n')

    for method, summary in payload['methods'].items():
        print(
            f'  {method:<6} best f1 {summary["best"]["f1"]:.4f}  '
            f'median f1 {summary["median"]["f1"]:.4f}  over {summary["settings"]} settings',
        )
    for record in payload['floors']:
        print(
            f'  floor {record["floor"]:>3}  k {record["k"]:>6.0f}  f1 {record["f1"]:.4f}  '
            f'omega {record["omega"]:.4f}  onmi {record["onmi"]:.4f}',
        )
    print(f'\nWrote {args.out}')
    return 0


def _summarise_only(corpus: str, spec: dict[str, Any], out: Path) -> int:
    """Write the grid summary for a corpus with no floor curve.

    Arguments:
        corpus: a key of :data:`CORPORA`.
        spec: its entry.
        out: the path written to.

    Returns:
        0.

    """
    planted = {}
    for stem in spec['stems']:
        truth = load_ground_truth(spec['truth'].format(stem=stem), 'data')
        planted[stem] = len(truth) if truth else 0
    payload = {
        'protocol': 'mean over seeds, mean over graphs, then best and median over settings',
        'corpus': corpus,
        'graphs': len(spec['stems']),
        'planted_k': planted,
        'methods': {method: _grid_summary(method, corpus) for method in SETTING_KEYS},
        **({} if (c7 := c7_summary(corpus)) is None else {'c7_methods': c7}),
        **({} if (und := undirected_summary(corpus)) is None else {'undirected_methods': und}),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + '\n')
    for method, summary in payload['methods'].items():
        print(
            f'  {method:<6} best omega {summary["best"]["omega"]:.4f}  '
            f'median omega {summary["median"]["omega"]:.4f}  over {summary["settings"]} settings',
        )
    print(f'\nWrote {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
