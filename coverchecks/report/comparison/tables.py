"""Module generating the comparison paper's tables."""

from __future__ import annotations

from typing import Any, cast

from research_helpers.build import TABLES
from research_helpers.latex import header, table

from coverchecks.methods.dcsbm import GRAPH_TOOL_VERSION
from coverchecks.report import sources
from coverchecks.report.common import (
    ARM_LABELS,
    BOTTOM,
    FULL,
    METHOD_ORDER,
    PLANTED_SUITES,
    RIGHT,
    SUITE_NAMES,
    TBP,
    WRAP,
    PlacedRegistry,
    _accuracy,
    _corpora,
    _cover_shape,
    _grouped_rows,
    _math,
    _method_rank,
    _num,
    _pct,
    _rule,
    _spell,
    _weight_arms,
    corpus_cell,
)

# the paper's float layout
COMPARISON_PLACEMENT: dict[str, tuple[str, str]] = {
    'tab:methods': (WRAP, RIGHT),
    'tab:projection': (FULL, BOTTOM),
    'tab:partition-ceiling': (FULL, TBP),
    'tab:overlap-subset': (FULL, BOTTOM),
    'tab:validation': (FULL, BOTTOM),  # tabularx
    'tab:grids': (FULL, BOTTOM),  # tabularx
    'tab:multiplicity': (FULL, BOTTOM),
    'tab:recovery-methods': (FULL, BOTTOM),
    'tab:methods-controls': (FULL, TBP),
    'tab:methods-sparse': (FULL, BOTTOM),
    'tab:corpora': (FULL, TBP),  # tabularx
    'tab:transfer': (FULL, TBP),
    'tab:size-floor': (WRAP, RIGHT),
    'tab:transfer-methods': (FULL, TBP),
    'tab:cover-shape': (FULL, TBP),
    'tab:weight-arms': (WRAP, RIGHT),
    'tab:weight-map': (FULL, BOTTOM),
    'tab:weight-only': (FULL, BOTTOM),
    'tab:werw': (WRAP, RIGHT),
    'tab:werw-replication': (FULL, BOTTOM),
    'tab:inertness': (FULL, BOTTOM),
    'tab:timing': (WRAP, RIGHT),
    'tab:timing-large': (WRAP, RIGHT),
    'tab:timing-density': (FULL, TBP),
    'tab:methods-scale': (FULL, BOTTOM),
}

comparison_tables = PlacedRegistry(TABLES, COMPARISON_PLACEMENT)


def _scientific(value: float) -> str:
    r"""Format a small positive number as maths-mode scientific notation, e.g. \\(5.2\\times 10^{-2}\\)."""
    mantissa, exponent = f'{value:.1e}'.split('e')
    return f'\\({mantissa}\\times 10^{{{int(exponent)}}}\\)'


@comparison_tables.register('tab:corpora')
def corpora_comparison() -> str:
    """Describe the datasets used by the paper."""
    return _corpora('comparison')


def _series(items: list[str], conjunction: str = 'and') -> str:
    """Join items with the serial comma ('a', 'a and b', 'a, b, and c')."""
    if len(items) <= 2:  # noqa: PLR2004
        return f' {conjunction} '.join(items)
    return ', '.join(items[:-1]) + f', {conjunction} ' + items[-1]


# the minimum p-value to display in full decimal notation
P_VALUE_FLOOR = 1e-4


def _p_value(value: float) -> str:
    """Render a p-value, in scientific notation below :data:`P_VALUE_FLOOR`."""
    return f'{value:.4f}' if value >= P_VALUE_FLOOR else _scientific(value)


@comparison_tables.register('tab:methods')
def methods() -> str:
    """Score every method against the baseline on each subset of the planted suite."""
    return _methods_table('lfr-om2', 'tab:methods', 'on the main suite')


@comparison_tables.register('tab:methods-sparse')
def methods_sparse() -> str:
    """Score every method against the baseline on each subset of the sparse suite."""
    low, high = sources.arcs_per_node('lfr-sparse')
    return _methods_table(
        'lfr-sparse',
        'tab:methods-sparse',
        f'on the sparse suite, whose graphs have {low:.1f} to {high:.1f} arcs per node',
    )


def _methods_table(suite: str, label: str, where: str) -> str:
    """Build `tab:methods` for one two-membership suite of 1,000 nodes."""
    # the band subset stays in `sources.SUBSETS` for other analyses but is not printed
    subsets = [name for name, _ in sources.SUBSETS if not name.startswith('band')]
    methods = (*sources.COMPARISON_METHODS, *sources.SECOND_BASELINES)
    by_method = {
        row.method: {row.subset: row for row in sources.compare_subsets(row.method, suite=suite)}
        for row in sources.methods_ranked(subsets[0], suite=suite, methods=methods)
    }
    ranked = sources.methods_ranked(subsets[-1], suite=suite, methods=methods)
    counts = {name: by_method[ranked[0].method][name].graphs for name in subsets}

    cells = {
        comparison.method: [f'{by_method[comparison.method][name].score:.4f}' for name in subsets]
        for comparison in ranked
    }
    cells[sources.BASELINE] = [f'{by_method[ranked[0].method][name].baseline:.4f}' for name in subsets]
    order = sorted(cells, key=lambda name: float(cells[name][-1]), reverse=True)
    labels = {sources.BASELINE: 'baseline', **dict.fromkeys(sources.SECOND_BASELINES, sources.CONTROL_LABEL)}
    rows = [
        [f'{name} ({labels[name]})' if name in labels else sources.printed_method(name), *cells[name]] for name in order
    ]

    whole = sources.realisation_margins(sources.WINNER, suite=suite, scope=subsets[0])

    detectable = rf'\(\mu \le {sources.DETECTABLE_MU}\)'
    if subsets[1:] != [detectable, f'{detectable}, overlapping']:
        msg = f'the spanning heading assumes the subsets all, {detectable}, and its overlapping part: {subsets}'
        raise ValueError(msg)
    return table(
        wide=True,
        spec='l' + 'c' * len(subsets),
        header_rows=[
            ['', '', r'\multicolumn{2}{c}{' + header(detectable) + '}'],
            [
                header('Method'),
                *(
                    header(f'{short} (\\(n = {counts[name]}\\))')
                    for short, name in zip(('all', 'all', 'ov.'), subsets, strict=True)
                ),
            ],
        ],
        prologue=[r'\cmidrule(lr){3-4}'],
        body_rows=rows,
        caption=(
            r'Mean accuracy against the planted cover (\(\Omega\)) ' + where + '. The protocol, the columns, the '
            r'realizations, and the order of the methods are those of Table~\ref{tab:methods}.'
            if label != 'tab:methods'
            else r'Mean accuracy against the planted cover (\(\Omega\)) ' + where + ' under the '
            r'matched selection protocol, in which the mean over seeds is taken first and the maximum over '
            r'settings second. The columns are all graphs, the graphs at \(\mu \le 0.5\), and those of them with '
            rf"planted overlap (\tabterm{{ov.}}). Each of the suite's {counts[subsets[0]] // len(whole)} graphs is drawn in "
            f'{_spell(len(whole))} realizations, each scored as a graph of its own, and every method is scored on the '
            r'same graphs. Methods, the partition baseline and the two controls amongst them, are ordered by the last '
            r'column.'
        ),
        label=label,
    )


# projection protocols, with their headings
_PROJECTION_PROTOCOLS = {
    'oracle': 'Matched',
    'heldout_graph': 'Held out',
    'default': 'Default',
    'median_setting': 'Median',
}


@comparison_tables.register('tab:recovery-methods')
def recovery_methods() -> str:
    """Tabulate the planted overlap recovered by every method's selected covers on the overlap subset."""
    rows = {row.method: row for row in sources.recovery_by_method()}
    [graphs] = {row.graphs for row in rows.values()}
    [levels] = {row.levels for row in rows.values()}

    def cell(value: float | None) -> str:
        return '---' if value is None else _num(f'{value:.2f}')

    body = [
        [
            f'{method} (baseline)' if method == sources.BASELINE else sources.printed_method(method),
            _pct(cast('float', rows[method].values['detected_overlap_pct']), 1),
            *(cell(rows[method].values[quantity]) for quantity in sources.METHOD_RECOVERY_QUANTITIES[1:]),
        ]
        for method in sorted(rows, key=METHOD_ORDER.index)
    ]
    planted = _series([_spell(int(level)) if level <= 10 else f'{level:.0f}' for level in levels])  # noqa: PLR2004
    return table(
        wide=True,
        spec='l' + 'c' * 5,
        header_rows=[
            [
                '',
                '',
                r'\multicolumn{2}{c}{' + header('Overlapping nodes') + '}',
                r'\multicolumn{2}{c}{' + header('Their memberships') + '}',
            ],
            [
                header('Method'),
                header('Detected overlap'),
                header('Precision'),
                header('Recall'),
                header('Precision'),
                header('Recall'),
            ],
        ],
        prologue=[r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}'],
        body_rows=body,
        caption=(
            f'Recovery of planted overlap by each method on the {graphs} graphs of the main suite with planted overlap '
            r'at \(\mu \le 0.5\), at the setting the matched protocol selects, as means over graphs. \tabterm{Detected overlap} '
            f'is the percentage of nodes placed in more than one community, against planted levels of {planted} '
            r'percent. \tabterm{Precision} and \tabterm{Recall} are those of the overlapping nodes and of their '
            r'memberships '
            r'(Section~\ref{sec:recovery}; Equations~\eqref{eq:membership-precision} '
            r'and~\eqref{eq:membership-recall}). A precision is averaged over the graphs on which the cover placed a '
            'node in more than one community, and a dash marks a quantity that is undefined for a partition.'
        ),
        label='tab:recovery-methods',
    )


@comparison_tables.register('tab:projection')
def projection() -> str:
    """Pair every method's score on the directed graphs with its score on their undirected projection."""
    subset = sources.SUBSETS[-1][0]
    by_protocol = {
        protocol: {row.method: row for row in sources.projection_pairs(subset, protocol)}
        for protocol in _PROJECTION_PROTOCOLS
    }
    matched = by_protocol['oracle']
    [graphs] = {row.graphs for rows in by_protocol.values() for row in rows.values()}
    # the directed column is the same as in `tab:methods`
    ranked = sources.methods_ranked(subset, methods=sources.COMPARISON_METHODS)
    table_two = {row.method: row.score for row in ranked}
    table_two[sources.BASELINE] = ranked[0].baseline
    for method, row in matched.items():
        assert abs(row.directed - table_two[method]) < 1e-12, method  # noqa: PLR2004
    body = [
        [
            f'{method} (baseline)' if method == sources.BASELINE else sources.printed_method(method),
            f'{matched[method].directed:.4f}',
            f'{matched[method].undirected:.4f}',
            *(_num(f'{by_protocol[protocol][method].difference:+.4f}') for protocol in _PROJECTION_PROTOCOLS),
        ]
        for method in sorted(matched, key=_method_rank)
    ]
    detectable = rf'\(\mu \le {sources.DETECTABLE_MU}\)'
    return table(
        wide=True,
        spec='l' + 'c' * (2 + len(_PROJECTION_PROTOCOLS)),
        header_rows=[
            [
                '',
                r'\multicolumn{2}{c}{' + header('Matched') + '}',
                rf'\multicolumn{{{len(_PROJECTION_PROTOCOLS)}}}{{c}}{{' + header('Undirected minus directed') + '}',
            ],
            [
                header('Method'),
                header('Directed'),
                header('Undirected'),
                *(header(label) for label in _PROJECTION_PROTOCOLS.values()),
            ],
        ],
        prologue=[rf'\cmidrule(lr){{2-3}}\cmidrule(lr){{4-{3 + len(_PROJECTION_PROTOCOLS)}}}'],
        body_rows=body,
        caption=(
            r'Mean accuracy against the planted cover (\(\Omega\)) of each method on the directed graphs of the main '
            r'suite and on their undirected projection, in which an edge joins two nodes wherever an arc runs between '
            r'them, over '
            f'the {graphs} graphs with planted overlap at {detectable}. The first two columns are under the matched '
            r'protocol of Table~\ref{tab:methods}. The last four give the mean difference, paired on the graph, under '
            r'the matched protocol and the three protocols of Section~\ref{sec:protocol} that use no reference cover on '
            r"the scored graph: held out, the method's default, and the median over settings. SLPA's grid on the "
            r'projection omits its direction-aware weighting.'
        ),
        label='tab:projection',
    )


# columns of `tab:methods-scale`
_SCALE_COLUMNS = (('lfr10k', 0), ('lfr10k', -1), ('lfr50k', 0), ('lfr50k', -1))


@comparison_tables.register('tab:methods-scale')
def methods_scale() -> str:
    """Score every method on the two-membership family at 10,000 and 50,000 nodes."""
    names = [name for name, _ in sources.SUBSETS]
    scores: dict[str, list[float]] = {}
    counts = []
    for suite, position in _SCALE_COLUMNS:
        subset = names[position]
        ranked = sources.methods_ranked(subset, suite=suite, methods=sources.COMPARISON_METHODS)
        counts.append(ranked[0].graphs)
        for row in ranked:
            scores.setdefault(row.method, []).append(row.score)
        scores.setdefault(sources.BASELINE, []).append(ranked[0].baseline)
    order = sorted(scores, key=lambda method: scores[method][-1], reverse=True)
    rows = [
        [
            f'{method} (baseline)' if method == sources.BASELINE else sources.printed_method(method),
            *(f'{v:.4f}' for v in scores[method]),
        ]
        for method in order
    ]
    realisations = {
        suite: len({sources.realisation_of(s.stem) for s in sources.method_scores(suite)})
        for suite in sources.SCALE_SUITES
    }
    head = [''] + [r'\multicolumn{2}{c}{' + header(f'{_grouped(n)} nodes') + '}' for n in (10_000, 50_000)]
    detectable = rf'\(\mu \le {sources.DETECTABLE_MU}\)'
    sub = [header('Method')] + [
        header(('all' if position == 0 else f'ov., {detectable}') + f' (\\(n = {n}\\))')
        for (_, position), n in zip(_SCALE_COLUMNS, counts, strict=True)
    ]
    return table(
        wide=True,
        spec='l' + 'c' * len(_SCALE_COLUMNS),
        header_rows=[head, sub],
        prologue=[r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}'],
        body_rows=rows,
        caption=(
            r'Mean accuracy against the planted cover (\(\Omega\)) on the 10,000-node and 50,000-node suites. '
            f'At 10,000 nodes, the full grid was evaluated in {_spell(realisations["lfr10k"])} realizations. '
            r'At 50,000 nodes, the graphs at \(\mu \le 0.6\) were evaluated in '
            + _spell(realisations['lfr50k'])
            + r' realizations. Each method is selected from its grid at that size, and the grids differ between the '
            r'sizes (Section~\ref{sec:comparison-scale}). Scores follow the matched protocol of '
            r'Table~\ref{tab:methods} and are reported for all graphs and for the subset with planted overlap (\tabterm{ov.}) at '
            r'\(\mu \le 0.5\). The two columns for all graphs span different ranges of \(\mu\) and are not '
            r'compared. Methods are ordered by the last column.'
        ),
        label='tab:methods-scale',
    )


# validation of method implementations against the paper's appendix
VALIDATION_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ('OSLOM', "Authors' binary, version 2.5", '---', 'None'),
    (
        'SLPA',
        'Implementation',
        'Score magnitudes of \\emph{cdlib} 0.4.1',
        'Direction and edge weights, a fallback label, grouping without connected components, nested communities kept, '
        'and a size-shaping stage',
    ),
    (
        'ego-splitting',
        'Implementation',
        'The published construction, and the undirected method on reciprocated graphs',
        'Direction and edge weights',
    ),
    (
        'CD-DAWN',
        'Reimplementation',
        "The authors' compiled binary",
        "Follows the authors' code in three respects where it departs from their pseudocode",
    ),
    ('CPMd', 'Implementation', 'A brute-force search, and \\emph{NetworkX} on reciprocated graphs', 'None'),
    (
        'link communities',
        'Reimplementation',
        '\\emph{linkcomm} 1.0-15',
        "The package's directed form, which keeps one edge of each reciprocated pair",
    ),
    (
        'CoDA',
        "Authors' library in \\emph{SNAP}, with a driver",
        "The authors' example binary",
        "The authors' first-order membership threshold, a node joining a community only through both of its memberships "
        'there, and the fit on one thread',
    ),
    ('Leiden', 'Package \\emph{leidenalg}, version 0.12.0', '---', 'None'),
    ('Infomap', "Authors' package \\emph{infomap}, version 2.15.1", "The authors' command-line binary", 'None'),
    (
        'DC-SBM',
        f'Library \\emph{{graph-tool}}, version {GRAPH_TOOL_VERSION}',
        "The library's own fit, run outside the wrapper",
        'None',
    ),
    (
        'WECAN',
        "Authors' R package, version 0.0.0.9000, with a wrapper",
        '---',
        'Covers read from the edge clusters, without the noise component',
    ),
)


@comparison_tables.register('tab:validation')
def validation() -> str:
    """Summarize how the code of each overlapping method and of the two controls relates to its publication."""
    methods = [*sources.COMPARISON_METHODS, *sources.SECOND_BASELINES, 'WECAN']
    if sorted(row[0] for row in VALIDATION_ROWS) != sorted(methods):
        msg = (
            f'VALIDATION_ROWS must name every overlapping method, the baseline, each control, and WECAN once: {methods}'
        )
        raise ValueError(msg)
    rows = [
        [sources.printed_method(method), code, checked, departure]
        for method, code, checked, departure in VALIDATION_ROWS
    ]
    return table(
        wide=True,
        spec='l' + ''.join(rf'>{{\hsize={share}\hsize\raggedright\arraybackslash}}X' for share in (0.68, 0.84, 1.48)),
        environment='tabularx',
        header_rows=[
            [header('Method'), header('Code'), header('Checked against'), header('Departure from the publication')],
        ],
        body_rows=rows,
        caption=(
            'How the code run for each method relates to its publication: the seven overlapping methods, the partition '
            'baseline, the two controls, Infomap and the DC-SBM, and WECAN, which was measured outside the main '
            r"comparison, in the order of this appendix's subsections. \tabterm{Code} is the authors' own, a "
            'published library, a reimplementation validated against an existing binary or package, or an implementation '
            r'validated by other means (Section~\ref{sec:implementation}). \tabterm{Checked against} names what the '
            'output was '
            'compared with, and the last column the departures from the published description that each subsection '
            'documents.'
        ),
        label='tab:validation',
    )


# the grid parameters for each method
_GRID_PARAMETERS: dict[str, tuple[tuple[str, str], ...]] = {
    'OSLOM': (('threshold', 'Significance threshold'), ('coverage', 'Coverage')),
    'SLPA': (
        ('threshold', r'Threshold \(r\)'),
        ('min_community_size', r'Lower size threshold \(s_{\min}\)'),
        ('use_dlpa_weights', 'Direction-aware weights'),
    ),
    'ego-splitting': (
        ('local', 'Local step'),
        ('resolution', 'Resolution'),
        ('min_community_size', 'Smallest community kept'),
    ),
    'CD-DAWN': (('rho0', r'Proximity threshold \(\rho_0\)'), ('theta0', r'Overlap threshold \(\theta_0\)')),
    'CPMd': (('k', r'Clique size \(k\)'),),
    'link communities': (('factor', r'Cut factor \(f\)'),),
    'CoDA': (('divisor', r'Communities \(K\)'),),
    'Leiden': (('resolution', 'Resolution'),),
    'Infomap': (('markov_time', 'Markov time'), ('num_trials', 'Trials')),
    'DC-SBM': (('model', 'Form'),),
}

# printed forms of non-numeric grid values
_GRID_WORDS = {
    False: 'no',
    True: 'yes',
    'components': 'components',
    'leiden': 'Leiden',
    'flat': 'flat',
    'nested': 'nested',
}

# the threshold for listing values in full rather than as a range
_GRID_LISTED = 3


def _grid_value(value: Any) -> str:
    """Return a grid value for printing: without trailing zeros and anything else by :data:`_GRID_WORDS`."""
    if isinstance(value, (bool, str)):
        return _GRID_WORDS[value]
    return f'{value:g}'


def _grid_values(levels: tuple[Any, ...]) -> str:
    """Return a parameter's values for printing."""
    if len(levels) <= _GRID_LISTED:
        return ', '.join(_grid_value(level) for level in levels)
    return f'{_grid_value(levels[0])} to {_grid_value(levels[-1])} ({len(levels)})'


def _grid_rows(grid: sources.MethodGrid) -> list[list[str]]:
    """Return a method's rows of `tab:grids`, one per parameter with its name, values, and default."""
    levels = dict(grid.parameters)
    default = dict(grid.default or ())
    names = _GRID_PARAMETERS[grid.method]
    if grid.method == 'CPMd':
        sizes = tuple(k for k in levels['k'] if k)
        assert len(sizes) + 1 == grid.settings, 'every clique size, and the default rule'
        return [[names[0][1], _grid_values(sizes), r'rule of \S\ref{sec:settings}']]
    if grid.method == 'CoDA':
        divisors, [fixed] = levels['divisor'], levels['k']
        assert len(divisors) + 1 == grid.settings, 'every divisor, and the fixed default'
        assert default['k'] == fixed, 'the fixed number of communities is the default'
        relative = (
            f'{_math("n")}/{_grid_value(divisors[0])} to {_math("n")}/{_grid_value(divisors[-1])} ({len(divisors)})'
        )
        return [[names[0][1], relative, f'{fixed}']]
    count = 1
    for name, _ in names:
        count *= len(levels[name])
    assert count == grid.settings, f'{grid.method}: the grid is the product of its parameters'
    assert set(levels) == {name for name, _ in names}, f'{grid.method}: every varied parameter has a row'
    if grid.default is None:  # the DC-SBM
        return [[label, _grid_values(levels[name]), 'shorter description'] for name, label in names]
    return [[label, _grid_values(levels[name]), _grid_value(default[name])] for name, label in names]


@comparison_tables.register('tab:grids')
def grids() -> str:
    """Tabulate every method's grid on the 1,000-node planted suites, with its values, default, settings, and seeds."""
    suites = (*sources.COMPARISON_SUITES, *sources.CAP_SUITES, *sources.SPARSE_SUITES)
    by_method = sources.method_grids()
    for suite in suites:
        assert sources.comparison_grid(suite) == {m: g.settings for m, g in by_method.items()}, (
            f'{suite}: the same grids'
        )
    columns = 6
    body: list[list[str]] = []
    for method in sorted(by_method, key=_method_rank):
        grid = by_method[method]
        rows = _grid_rows(grid)
        name = f'{method} (baseline)' if method == sources.BASELINE else sources.printed_method(method)
        span = (lambda text: f'\\multirow{{{len(rows)}}}{{*}}{{{text}}}') if len(rows) > 1 else (lambda text: text)  # noqa: B023
        block = [
            [span(name), *rows[0], span(f'{grid.settings}'), span(f'{grid.seeds}')],
            *[['', *row, '', ''] for row in rows[1:]],
        ]
        body += [*([_rule(columns)] if body else []), *block]
    deterministic = [sources.printed_method(m) for m in sorted(by_method, key=_method_rank) if by_method[m].seeds == 1]
    assert deterministic == ['CPMd', 'LinkCommunities'], deterministic
    [stochastic] = {g.seeds for g in by_method.values() if g.seeds > 1}
    assert stochastic > 1
    return table(
        wide=True,
        spec='ll' + '>{\\raggedright\\arraybackslash}X' * 2 + 'cc',
        environment='tabularx',
        header_rows=[
            [
                header('Method'),
                header('Parameter'),
                header('Values'),
                header('Default'),
                header('Settings'),
                header('Seeds'),
            ],
        ],
        body_rows=body,
        caption=(
            f"Each method's grid on the {_spell(len(suites))} planted suites of 1,000 nodes: the parameters varied, the "
            'values each took, and the documented default, with the number of settings in the grid and of random seeds '
            f'run at each setting. A parameter with more than {_spell(_GRID_LISTED)} values is given as its range, with '
            r"the number of its values in parentheses, and \(n\) is the number of nodes. CPMd's default and CoDA's "
            'fixed default are each a further setting of their grids, and the default of the DC-SBM is, on each graph, '
            'the form with the shorter description length. '
            f'{deterministic[0]} and {deterministic[1]} are deterministic, and each of their settings was run once.'
        ),
        label='tab:grids',
    )


@comparison_tables.register('tab:overlap-subset')
def overlap_subset() -> str:
    """Report the subset with a win predicted by the mechanism, with paired margins and significance."""
    subset = [name for name, _ in sources.SUBSETS][-1]
    ranked = sources.methods_ranked(subset, methods=sources.COMPARISON_METHODS)
    # parameter sets
    points = {
        row.method: sources.points_positive(sources.parameter_set_differences(row.method, subset)) for row in ranked
    }
    [parameter_sets] = {total for _, total in points.values()}
    # Holm's correction
    corrected = sources.versus_family()
    assert all(corrected[row.method, 'lfr-om2'].p_value == row.p_value for row in ranked), 'the same tests'
    rows = [
        [
            sources.printed_method(row.method),
            f'{row.score:.4f}',
            f'\\({row.margin:+.4f}\\)',
            f'{row.wins}/{row.compared}',
            '{}/{}'.format(*points[row.method]),
            _p_value(corrected[row.method, 'lfr-om2'].p_holm),
        ]
        for row in ranked
    ]
    return table(
        spec='@{}lcccc@{\\hspace{6pt}}c@{}',
        environment='tabular',
        header_rows=[
            [
                header('Method'),
                header('\\(\\Omega\\)'),
                header('Margin'),
                header('Wins'),
                header('Sets'),
                header('\\(p\\)'),
            ],
        ],
        body_rows=rows,
        caption=(
            r'Mean accuracy against the planted cover (\(\Omega\)) of each overlapping method on the '
            f'{ranked[0].graphs} graphs with planted overlap at '
            r'\(\mu \le 0.5\). Margins are against '
            f'{sources.BASELINE} '
            r'(\(\Omega = '
            f'{ranked[0].baseline:.4f}'
            r"\)), paired on the graph, and \(p\) is from the Wilcoxon signed-rank test, corrected by Holm's procedure "
            f'over the {len(corrected)} tests of its family (Section~\\ref{{sec:protocol}}). \\tabterm{{Wins}} exclude graphs '
            r'on which the two scored identically, as that test does. \tabterm{Sets} counts the '
            f'{_spell(parameter_sets)} parameter sets, each a mixing parameter and a planted-overlap level, at which '
            r'the margin averaged over the realizations was positive.'
        ),
        label='tab:overlap-subset',
    )


@comparison_tables.register('tab:cover-shape')
def cover_shape_comparison() -> str:
    """Describe the covers returned by each method configuration, for the comparison paper."""
    return _cover_shape('comparison')


# labels for each accuracy metric in the transfer tables
TRANSFER_LABELS = {'f1': 'F\\(_1\\)', 'omega': '\\(\\Omega\\)', 'onmi': '\\(\\text{NMI}_{\\max}\\)'}

# metrics to include for each method in the transfer tables
TRANSFER_METHOD_METRICS = ('omega', 'f1')


@comparison_tables.register('tab:transfer-methods')
def transfer_methods() -> str:
    """Tabulate every method on both transfer datasets, at its best, median, and held-out setting."""
    corpora = list(sources.TRANSFER_CORPORA)
    by_corpus = {corpus: sources.transfer_methods(corpus, controls=True) for corpus in corpora}
    readings = ('best', 'median', 'heldout')
    span = len(readings)
    columns = 4 + span * len(TRANSFER_METHOD_METRICS)
    body: list[list[str]] = []
    for corpus in corpora:
        block = []
        for row in sorted(by_corpus[corpus], key=lambda r: _method_rank(r.method)):
            cells = [getattr(row, reading).get(metric) for metric in TRANSFER_METHOD_METRICS for reading in readings]
            block.append(
                [
                    sources.printed_method(row.method),
                    str(row.settings),
                    f'{row.k_median:.0f}',
                    *('---' if value is None else _num(f'{value:.4f}') for value in cells),
                ],
            )
        body += [*([_rule(columns)] if body else []), *_grouped_rows(corpus_cell(corpus), block)]
    depths = list(sources.oslom_depth_accuracy(corpora[0]))
    wtc_low, wtc_high = sources.planted_communities('wiki-topcats', pooled=True)
    eu_k, _ = sources.planted_communities('email-Eu-core')
    subsamples = by_corpus['wiki-topcats'][0].graphs
    labels = {'best': 'Best', 'median': 'Median', 'heldout': 'Held out'}
    return table(
        wide=True,
        spec='ll' + 'c' * (columns - 2),
        environment='tabular',
        setup=r'\setlength{\tabcolsep}{3.5pt}',
        header_rows=[
            [
                '',
                '',
                '',
                '',
                *(
                    r'\multicolumn{' + str(span) + r'}{c}{' + header(TRANSFER_LABELS[m]) + '}'
                    for m in TRANSFER_METHOD_METRICS
                ),
            ],
            [
                header('Dataset'),
                header('Method'),
                header('Settings'),
                header('Median \\(k\\)'),
                *(header(labels[reading]) for _ in TRANSFER_METHOD_METRICS for reading in readings),
            ],
        ],
        prologue=[
            ''.join(
                f'\\cmidrule(lr){{{5 + span * i}-{4 + span * (i + 1)}}}' for i in range(len(TRANSFER_METHOD_METRICS))
            ),
        ],
        body_rows=body,
        caption=(
            r'Accuracy of every method on the two real directed graphs that carry a reference cover. '
            f'\\corpus{{wiki-topcats}} is {_spell(subsamples)} subsamples of {wtc_low} to {wtc_high} editorial '
            r'categories each, an overlapping reference, and \corpus{email-Eu-core} is one graph whose '
            f'{eu_k} departments form a partition. Leiden is the partition baseline, and Infomap and the DC-SBM are the '
            'controls. '
            r"Each method's grid is its grid on the planted suites at 1,000 nodes (Section~\ref{sec:settings}), with "
            f'three lower thresholds added for OSLOM, which is run at each of {_spell(len(depths))} search '
            f'depths ({_series(depths)}). \\tabterm{{SLPA (no shaping)}} is run without its size-shaping stage, and '
            r'each stochastic method at five seeds. \tabterm{Settings} is the size of each grid, and '
            r'\tabterm{Median \(k\)} is the median community count '
            r'over its settings. Each setting is averaged over seeds and graphs, and each index is read at its own '
            r"best, median, and held-out setting. Held-out selection chooses each subsample's setting on the other "
            f'{subsamples - 1}, and is undefined on \\corpus{{email-Eu-core}}, a single graph.'
        ),
        label='tab:transfer-methods',
    )


@comparison_tables.register('tab:multiplicity')
def multiplicity() -> str:
    """Tabulate OSLOM against the partition baseline as the membership cap rises from two to five."""
    cells = sources.multiplicity_margins()
    caps = sorted({cell.cap for cell in cells})
    columns = len(sources.MULTIPLICITY_INDICES) + 4
    body: list[list[str]] = []
    for cap in caps:
        block = [
            [
                _pct(cell.planted_overlap, 0),
                *(
                    f'{_signed(cell.margin[index], 4)} ({cell.positive[index]}/{cell.graphs})'
                    for index in sources.MULTIPLICITY_INDICES
                ),
                f'{cell.realisations_positive}/{cell.realisations}',
                f'{cell.points_positive}/{cell.points}',
            ]
            for cell in cells
            if cell.cap == cap
        ]
        body += [
            *([_rule(columns)] if body else []),
            *_grouped_rows(SUITE_NAMES[sources.MULTIPLICITY_SUITES[cap]], block),
        ]
    seeds = 5
    [points] = {cell.points for cell in cells}
    [realisations] = {cell.realisations for cell in cells}
    return table(
        wide=True,
        spec='l' + 'c' * (columns - 1),
        environment='tabular',
        header_rows=[
            ['', '', '', '', '', r'\multicolumn{2}{c}{' + header('\\(\\Omega\\) positive') + '}'],
            [
                header('Suite'),
                header('Overlap'),
                header('\\(\\Omega\\)'),
                header('\\(\\text{NMI}_{\\max}\\)'),
                header('F\\(_1\\)'),
                header('Realizations'),
                header('Mixing values'),
            ],
        ],
        prologue=[f'\\cmidrule(lr){{{columns - 1}-{columns}}}'],
        body_rows=body,
        caption=(
            r"OSLOM's margin over the partition baseline as the number of communities each "
            f'overlapping node belongs to rises from {_spell(caps[0])} to {_spell(caps[-1])}, on the graphs with '
            r'planted overlap at \(\mu \le 0.5\), paired graph by graph over ten realizations of each, every method at '
            f'{_spell(seeds)} seeds under the matched protocol. Suites are named as in Table~\\ref{{tab:corpora}}, and '
            r'\tabterm{Overlap} is the percentage of nodes planted in more than one community. Parentheses give the '
            r'graphs on which the margin was positive. The two columns under \tabterm{\(\Omega\) positive} count the '
            r'realizations whose '
            r'\(\Omega\) margin, '
            f"averaged over the row's {_spell(points)} mixing parameters, was positive, and the mixing parameters "
            f'whose \\(\\Omega\\) margin, averaged over the {_spell(realisations)} realizations, was positive. '
            r'\(\text{NMI}_{\max}\) and F\(_1\) are read at the setting \(\Omega\) selects, and their '
            "margins may be read for sign but not compared in size with \\(\\Omega\\)'s."
        ),
        label='tab:multiplicity',
    )


# the robustness suites
_CONTROL_FAMILIES = tuple((suite, SUITE_NAMES[suite]) for suite in ('sbm', 'lfr-om3', 'lfr-om4', 'lfr-om5'))


@comparison_tables.register('tab:methods-controls')
def methods_controls() -> str:
    """Score every method on the robustness suites, on the subsets and protocol of `tab:methods`."""
    subsets = [name for name, _ in sources.SUBSETS if not name.startswith('band')]
    body: list[list[str]] = []
    counts, realisations, grids = set(), set(), set()
    for suite, family in _CONTROL_FAMILIES:
        scores = sources.method_scores(suite, methods=sources.COMPARISON_METHODS)
        methods = sorted({s.method for s in scores} - {sources.BASELINE})
        rows = {method: {c.subset: c for c in sources.compare_subsets(method, suite=suite)} for method in methods}
        cells = {method: [rows[method][name].score for name in subsets] for method in methods}
        cells[sources.BASELINE] = [rows[methods[0]][name].baseline for name in subsets]
        counts.add(tuple(rows[methods[0]][name].graphs for name in subsets))
        realisations.add(len({sources.realisation_of(s.stem) for s in scores}))
        grids.add((len({s.mu for s in scores}), len({s.planted_overlap for s in scores})))
        block = [
            [
                f'{method} (baseline)' if method == sources.BASELINE else sources.printed_method(method),
                *(f'{v:.4f}' for v in cells[method]),
            ]
            for method in sorted(cells, key=lambda m: cells[m][-1], reverse=True)
        ]
        # the suite runs upright along its block, centred by an empty column of no width ahead of the label
        upright = f'\\rotatebox[origin=c]{{90}}{{{family}}}'
        body += [*([_rule(len(subsets) + 3)] if body else []), *(['', *row] for row in _grouped_rows(upright, block))]
    if len(counts) != 1 or len(realisations) != 1 or len(grids) != 1:
        msg = (
            'the header gives one n per column and the caption one grid and one count of realizations for every family'
        )
        raise ValueError(msg)
    [count], [n_realisations], [_grid] = counts, realisations, grids
    return table(
        wide=True,
        spec='@{}ccl' + 'c' * len(subsets),
        header_rows=[
            [
                '',
                '',
                header('Method'),
                *(
                    header(f'{short} (\\(n = {n}\\))')
                    for short, n in zip(('all', subsets[1], f'{subsets[1]}, ov.'), count, strict=True)
                ),
            ],
        ],
        body_rows=body,
        caption=(
            r'Mean accuracy against the planted cover (\(\Omega\)) on the robustness suites of '
            r'Section~\ref{sec:generalisation}, on the subsets of Table~\ref{tab:methods} and under its matched '
            r'protocol. The block-model suite replaces the generator with the directed block model, and the other three '
            r'raise the main suite to three, four, and five memberships per overlapping node. Every suite is built on the '
            f'grid of the main suite, and each of its {count[0] // n_realisations} graphs is drawn in '
            f'{_spell(n_realisations)} realizations, each scored as a graph of its own. The heading '
            r'\tabterm{ov.} marks the graphs with planted overlap. Suites are named as in Table~\ref{tab:corpora}. Within each '
            r'suite the methods, the '
            r'partition baseline amongst them, are ordered by the last column.'
        ),
        label='tab:methods-controls',
    )


@comparison_tables.register('tab:transfer')
def transfer() -> str:
    """Tabulate both methods on the two real transfer datasets, at their best and median settings."""
    corpora = list(sources.TRANSFER_CORPORA)
    by_corpus = {corpus: sources.transfer(corpus) for corpus in corpora}
    wiki, eu = corpora
    seeds = sources.transfer_seeds()
    [slpa_seeds] = {seeds[corpus, 'SLPA'] for corpus in corpora}
    metric_headers = [header(TRANSFER_LABELS[m]) for m in sources.TRANSFER_METRICS]
    span = len(sources.TRANSFER_METRICS)
    columns = 4 + 2 * span
    body: list[list[str]] = []
    for corpus in corpora:
        block = [
            [
                row.method,
                str(row.settings),
                f'{row.k_median:.0f}',
                *(f'{row.best[metric]:.4f}' for metric in sources.TRANSFER_METRICS),
                *(f'{row.median[metric]:.4f}' for metric in sources.TRANSFER_METRICS),
            ]
            for row in sorted(by_corpus[corpus], key=lambda r: _method_rank(r.method))
        ]
        body += [*([_rule(columns)] if body else []), *_grouped_rows(corpus_cell(corpus), block)]
    return table(
        wide=True,
        spec='ll' + 'c' * (columns - 2),
        header_rows=[
            [
                '',
                '',
                '',
                '',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Best setting') + '}',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Median setting') + '}',
            ],
            [
                header('Dataset'),
                header('Method'),
                header('Settings'),
                header('Median \\(k\\)'),
                *metric_headers,
                *metric_headers,
            ],
        ],
        prologue=[
            r'\cmidrule(lr){5-' + str(4 + span) + r'}\cmidrule(lr){' + str(5 + span) + '-' + str(4 + 2 * span) + '}',
        ],
        body_rows=body,
        caption=(
            r'OSLOM at its default search depth (10/50) alone, and SLPA with its size-shaping stage, on the first five '
            f'{corpus_cell(wiki)} subsamples and on {corpus_cell(eu)}, at their best and median settings. '
            r'\tabterm{Settings} and \tabterm{Median \(k\)} are as in Table~\ref{tab:transfer-methods}, each setting is '
            r'averaged over seeds and graphs '
            r'before the best and the median are taken, and each index takes its own best setting. '
            f'OSLOM was run at {_spell(seeds[wiki, "OSLOM"])} seeds on {corpus_cell(wiki)} and '
            f'{_spell(seeds[eu, "OSLOM"])} on {corpus_cell(eu)}, and SLPA at {_spell(slpa_seeds)} on both.'
        ),
        label='tab:transfer',
    )


@comparison_tables.register('tab:size-floor')
def size_floor() -> str:
    """Report the effect of discarding small communities on accuracy, on real data."""
    floors = sources.size_floor()
    oslom_seeds = sources.transfer_seeds()['wiki-topcats', 'OSLOM']
    body = [
        [
            str(floor.floor),
            f'{floor.k:.0f}',
            f'{floor.avg_size:.0f}',
            f'{floor.f1:.4f}',
            f'{floor.omega:.4f}',
            f'{floor.onmi:.4f}',
        ]
        for floor in floors
    ]
    return table(
        spec='cccccc',
        environment='tabular',
        header_rows=[
            [
                header('Floor'),
                header('\\(k\\)'),
                header('Mean size'),
                header('F\\(_1\\)'),
                header('\\(\\Omega\\)'),
                header('\\(\\text{NMI}_{\\max}\\)'),
            ],
        ],
        body_rows=body,
        caption=(
            r"OSLOM's covers on the first five \corpus{wiki-topcats} subsamples, scored at four size floors, each "
            f'subsample at the setting most accurate on it, averaged over {_spell(oslom_seeds)} seeds and then over '
            r'subsamples. Communities with fewer members than the floor are discarded before scoring, and nothing is '
            r're-detected.'
        ),
        label='tab:size-floor',
    )


def _signed(value: float, places: int) -> str:
    """Format a signed number for a cell or caption, with a typographic minus."""
    return _num(f'{value:+.{places}f}')


# the replication of the WERW-Kpath experiment described in the original study
WERW_REPLICATION_LABELS = {'none': 'No weights', 'constant': 'Constant', 'werw': 'WERW-Kpath', 'werw_u': 'Uniform'}


@comparison_tables.register('tab:werw-replication')
def werw_replication() -> str:
    """Tabulate WERW-Kpath for OSLOM under the original study's conditions, by mixing parameter."""
    rows = sources.werw_replication()
    arms = sources.WERW_REPLICATION_ARMS
    weighted = arms[1:]
    body = [
        [
            f'{row.mu:.1f}',
            f'{row.realised_mu:.3f}',
            *(f'{row.nmi[arm]:.4f}' for arm in arms),
            *(f'{row.versus_none[arm][0]}/{row.versus_none[arm][1]}' for arm in weighted),
        ]
        for row in rows
    ]
    top = rows[-1]
    span = len(weighted)
    return table(
        wide=True,
        spec='c' * (2 + len(arms) + span),
        header_rows=[
            [
                '',
                '',
                r'\multicolumn{' + str(len(arms)) + r'}{c}{' + header('Mean NMI') + '}',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Gains/losses against no weights') + '}',
            ],
            [
                header('\\(\\mu\\)'),
                header('Realized \\(\\mu\\)'),
                *(header(WERW_REPLICATION_LABELS[arm]) for arm in arms),
                *(header(WERW_REPLICATION_LABELS[arm]) for arm in weighted),
            ],
        ],
        prologue=[f'\\cmidrule(lr){{3-{2 + len(arms)}}}\\cmidrule(lr){{{3 + len(arms)}-{2 + len(arms) + span}}}'],
        body_rows=body,
        caption=(
            r'OSLOM with and without edge weights on undirected LFR graphs built to the conditions of the study that '
            f"reported the weighting scheme's gain (Section~\\ref{{sec:preweighting}}), {top.graphs} graphs at each mixing "
            r'parameter, each run ten times, and scored by the normalized mutual information that study uses. The '
            r'weighted runs assign unit weight to every edge (\tabterm{Constant}), \tabterm{WERW-Kpath} as published, or '
            r'its uniform reading without the reinforcement (\tabterm{Uniform}).'
            r' A graph counts as a gain or a loss when a paired \(t\)-test over its ten '
            r'runs gives \(p < 0.001\), the original criterion.'
        ),
        label='tab:werw-replication',
    )


# how the WERW-Kpath choices are represented in the table
WERW_CHOICES = {'reinforced': 'R', 'uniform': 'U', 'degree': 'D', 'out': '→', 'both': '↔'}

# `tab:werw`'s layout
WERW_LAYOUT = 'slashes'  # narrower


def _werw_choices(arm: str) -> list[str]:
    """Split a variant's name into its four choices, in their printed form."""
    selection, traversal, kappa, start = arm.split('/')
    return [WERW_CHOICES[selection], WERW_CHOICES[traversal], kappa.removeprefix('k'), WERW_CHOICES[start]]


def _werw(layout: str) -> str:
    """Tabulate edge pre-weighting, paired against the control on the same graph and setting, in one of two layouts."""
    arms = sources.werw_arms()
    deltas = [
        [_num(f'{value:+.4f}') for value in (arm.mean_delta, arm.median_delta, arm.mean_delta_hard)] for arm in arms
    ]
    # the last two columns are wins and losses
    counts = [[str(arm.wins), str(arm.losses)] for arm in arms]
    unit = sources.unit_weight_arm().arm
    unit_row = [
        *(_num(f'{value:+.4f}') for value in (unit.mean_delta, unit.median_delta, unit.mean_delta_hard)),
        str(unit.wins),
        str(unit.losses),
    ]
    per_arm = {arm.pairs for arm in (*arms, unit)}
    assert len(per_arm) == 1, f'arms carry different pair counts: {sorted(per_arm)}'
    delta_heads = [header('Mean'), header('Med.'), header('\\(\\mu \\ge 0.5\\)')]
    if layout == 'columns':
        names = [_werw_choices(arm.arm) for arm in arms]
        lead = 4
        first = [r'\multicolumn{4}{c}{' + header('Variant') + '}']
        second = [header('Sel.'), header('Trav.'), header('\\(\\kappa\\)'), header('Start')]
        spec = 'llcl'
    else:
        names = [['/'.join(_werw_choices(arm.arm))] for arm in arms]
        lead = 1
        first = ['']
        second = [header('Variant')]
        spec = 'l'
    named = (
        r'Each variant is named by four choices: how a walk selects its next edge, reinforced (\tabterm{R}) by the '
        r'weights accumulated so far, as published, or uniformly (\tabterm{U}), whether it traverses out-edges '
        r'(\tabterm{→}) only or edges in both directions (\tabterm{↔}), its maximum length \(\kappa\), and whether its '
        r'first vertex is drawn in proportion to degree (\tabterm{D}) or uniformly (\tabterm{U}).'
    )
    if layout == 'columns':
        named = named.replace('how a walk selects its', r'how a walk selects (\tabterm{sel.}) its').replace(
            'whether it traverses',
            r'whether it traverses (\tabterm{trav.})',
        )
    return table(
        wide=True,
        spec=spec + 'c' * 5,
        header_rows=[
            [*first, r'\multicolumn{3}{c}{' + header('\\(\\Delta\\)') + '}', '', ''],
            [*second, *delta_heads, header('Wins'), header('Loss.')],
        ],
        prologue=[
            f'\\cmidrule(lr){{{lead + 1}-{lead + 3}}}' + (f'\\cmidrule(lr){{1-{lead}}}' if layout == 'columns' else ''),
        ],
        body_rows=[
            *([*name, *delta, *count] for name, delta, count in zip(names, deltas, counts, strict=True)),
            _rule(lead + 5),
            [*(['Unit weights'] if lead == 1 else [rf'\multicolumn{{{lead}}}{{l}}{{Unit weights}}']), *unit_row],
        ],
        caption=(
            r'Change in \(\Omega\) accuracy for each WERW-Kpath pre-weighting variant relative to the unweighted '
            r'control on the same graph, threshold, and coverage. ' + named + r' The last row gives unit weights '
            r"passed to the weighted configuration, \texttt{-w}, at the same settings. \(\Delta\) is the row's score "
            r'minus the control score, its mean (also at \(\mu \ge 0.5\) alone) and median (\tabterm{Med.}) over '
            r'the paired comparisons. \tabterm{Wins} and \tabterm{Loss.} count the positive and negative differences. Each row '
            r'has '
            f"{per_arm.pop()} comparisons, the 36 graphs of the suite's first realization at 15 settings, and all "
            r'remaining pairs are exact ties.'
        ),
        label='tab:werw',
    )


@comparison_tables.register('tab:werw')
def werw() -> str:
    """Tabulate edge pre-weighting, paired against the control on the same graph and setting."""
    return _werw(WERW_LAYOUT)


@comparison_tables.register('tab:inertness')
def inertness() -> str:
    """Tabulate the range of OSLOM's accuracy on each suite reachable by tuning."""
    columns = 7
    by_suite: dict[str, dict[str, list[list[str]]]] = {}
    for row in sources.inertness():
        suite, arm = INERTNESS_ROWS[row.suite]
        by_suite.setdefault(suite, {}).setdefault(arm, []).append(
            [row.axis, str(row.levels), f'{row.low:.4f}', f'{row.high:.4f}', f'{row.spread:.4f}'],
        )
    rows: list[list[str]] = []
    for suite, arms in by_suite.items():
        block = [line for arm, lines in arms.items() for line in _grouped_rows(ARM_LABELS[arm], lines)]
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(suite, block)]
    return table(
        wide=True,
        spec='lll' + 'c' * (columns - 3),
        header_rows=[
            [
                header('Suite'),
                header('Weights'),
                header('Parameter'),
                header('Levels'),
                header('Worst'),
                header('Best'),
                header('Spread'),
            ],
        ],
        body_rows=rows,
        caption=(
            r"Mean accuracy at each level of OSLOM's two parameters, its threshold and its coverage, on the planted "
            r'suites over ten realizations of each, averaged over the levels of the other parameter. \tabterm{Levels} '
            r'is the number of values the parameter took, \tabterm{Worst} and \tabterm{Best} are the lowest and highest '
            r'of those means, and \tabterm{Spread} is their difference. The suites are named as in Table~\ref{tab:corpora}.'
        ),
        label='tab:inertness',
    )


# the mapping from the record's suite names to the planted suite and OSLOM configuration
INERTNESS_ROWS = {
    'unweighted suite': (PLANTED_SUITES['LFR planted-overlap'][0], 'unweighted'),
    'weighted suite, unweighted': (PLANTED_SUITES['LFR weighted planted-overlap'][0], 'unweighted'),
    'weighted suite, weighted': (PLANTED_SUITES['LFR weighted planted-overlap'][0], 'weighted'),
}


def _grouped(value: int) -> str:
    """Set an integer with comma thousands separators."""
    return f'{value:,}'


def _kilo(nodes: int) -> str:
    """Return a graph size in thousands with a lower-case k."""
    if nodes % 1000:
        msg = f'{nodes} nodes is not a whole number of thousands'
        raise ValueError(msg)
    return f'{nodes // 1000:,}k'


def _seconds(value: float) -> str:
    """Format a wall-clock time at a precision that follows its magnitude, across four orders of magnitude."""
    if value < 10:  # noqa: PLR2004
        return f'{value:.2f}'
    if value < 100:  # noqa: PLR2004
        return f'{value:.1f}'
    return _grouped(round(value))


@comparison_tables.register('tab:timing')
def timing() -> str:
    """Report each method's wall-clock time across the size ladder, and how steeply it grows."""
    measured = sources.timings()
    ladder = measured[0].sizes
    rows = [
        [sources.printed_method(entry.method)]
        + [_seconds(value) for value in entry.seconds]
        + [f'{entry.exponent:.2f}', f'{entry.r_squared:.3f}']
        for entry in measured
    ]
    cheapest = measured[0]
    sources.ladder_series()
    return table(
        wide=True,
        spec='l' + 'c' * (len(ladder) + 2),
        header_rows=[
            [header('Method')] + [header(_kilo(size)) for size in ladder] + [header('Exp.'), header(_math('R^{2}'))],
        ],
        body_rows=rows,
        caption=(
            f'Median wall-clock time in seconds per run over {_spell(cheapest.seeds)} seeds, on one '
            'core of cluster nodes of a single series, with each method at its documented default setting. Columns '
            'give the number of nodes in thousands (k). The graphs are a single planted family at constant density, so '
            r'edges rise with nodes. \tabterm{Exp.} is the least-squares slope of \(\log\) seconds on '
            '\\(\\log n\\), and \\(R^{2}\\) is the coefficient of determination of that fit. '
            f'Methods are ordered by their time at {ladder[-1]:,} nodes, the fastest first.'
        ),
        label='tab:timing',
    )


@comparison_tables.register('tab:timing-large')
def timing_large() -> str:
    """Report the size rungs above the timing ladder, on the ladder's node series."""
    rungs = sources.timing_sizes()
    sizes = sources.TIMING_LARGE_SIZES
    order = [t.method for t in sources.timings()]
    if set(order) != set(rungs):
        msg = f'the caption says the methods are those of tab:timing: {sorted(set(order) ^ set(rungs))}'
        raise ValueError(msg)
    rows = [[sources.printed_method(method)] + [_seconds(rungs[method][n].seconds) for n in sizes] for method in order]
    cells = [cell for by_size in rungs.values() for cell in by_size.values()]
    degree = {round(cell.mean_degree, 1) for cell in cells}
    return table(
        wide=True,
        spec='l' + 'c' * len(sizes),
        header_rows=[[header('Method')] + [header(_kilo(n)) for n in sizes]],
        body_rows=rows,
        caption=(
            r'Median wall-clock time in seconds per run at three larger sizes of the planted family of '
            r"Table~\ref{tab:timing}, in thousands of nodes (k), with that table's seeds, core, settings, node series, "
            r'and order of methods. The requested density is unchanged, and the realized mean degree was '
            f'{min(degree):.1f} to {max(degree):.1f}. Each size of each method ran as a separate job.'
        ),
        label='tab:timing-large',
    )


@comparison_tables.register('tab:timing-density')
def timing_density() -> str:
    """Report cost against density, and growth measured within one job at each density."""
    rungs = sources.timing_density()
    exponents = sources.density_exponents()
    degrees = list(sources.TIMING_DEGREES.values())
    small, large = sources.TIMING_DENSITY_SIZES
    order = [t.method for t in sources.timings()]
    if set(order) != set(rungs):
        msg = f'the caption says the methods are those of tab:timing: {sorted(set(order) ^ set(rungs))}'
        raise ValueError(msg)

    def seconds(cell: sources.TimingCell) -> str:
        # a measurement that reached the limit on every seed is shown as a lower bound
        return f'> {_seconds(cell.timeout)}' if cell.timed_out == cell.seeds else _seconds(cell.seconds)

    rows = [
        [
            sources.printed_method(method),
            *(seconds(rungs[method][(large, d)]) for d in degrees),
            *(f'{exponents[method][d]:.2f}' if d in exponents[method] else '' for d in degrees),
        ]
        for method in order
    ]
    censored = any(cell.timed_out == cell.seeds for method in order for cell in rungs[method].values())
    realised = [rungs['Leiden'][(large, d)] for d in degrees]
    head = [
        '',
        r'\multicolumn{3}{c}{' + header(f'Seconds at {_grouped(large)} nodes') + '}',
        r'\multicolumn{3}{c}{' + header(f'Exponent, {_grouped(small)} to {_grouped(large)} nodes') + '}',
    ]
    return table(
        wide=True,
        spec='l' + 'c' * (2 * len(degrees)),
        header_rows=[head, [header('Method'), *[header(f'Degree {d}') for d in degrees] * 2]],
        prologue=[r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}'],
        body_rows=rows,
        caption=(
            f'Wall-clock time against density. The planted family of Table~\\ref{{tab:timing}}, which requests a mean '
            f'degree of {sources.TIMING_LADDER_DEGREE}, was rebuilt at requested mean degrees of '
            f'{_series([_spell(d) for d in degrees])}, realized as '
            f'{_series([f"{c.mean_degree:.1f}" for c in realised])} at {large:,} '
            f'nodes. Seconds are medians over '
            f'{_spell(realised[0].seeds)} seeds. Each exponent is the slope between the two sizes, both timed in one '
            r'job on one node, and the seconds at different degrees come from separate jobs. '
            + (
                r'A cell in which every seed reached the time limit shows the limit as a lower bound and has no '
                r'exponent. '
                if censored
                else ''
            )
            + r'Methods are in the order of Table~\ref{tab:timing}.'
        ),
        label='tab:timing-density',
    )


@comparison_tables.register('tab:weight-arms')
def weight_arms_comparison() -> str:
    """Tabulate five methods on the weighted suite."""
    return _weight_arms(sources.WEIGHTED_METHODS)


def _contrast(value: float) -> str:
    """Return a weight contrast (whole from 3, to one decimal from 1, and to two below)."""
    if value >= 3:  # noqa: PLR2004
        return f'{value:.0f}'
    return f'{value:.1f}' if value >= 1 else f'{value:.2f}'


@comparison_tables.register('tab:weight-map')
def weight_map() -> str:
    """Tabulate the point at which withholding the weights stops helping OSLOM.

    By weight contrast and topological mixing.
    """
    cells = sources.weight_map()
    graphs = sources.weight_map_graphs()
    mus = sorted({cell.mu for cell in cells})  # ty: ignore[invalid-argument-type]
    levels = sorted({cell.weight_mu for cell in cells})
    by_point = {(cell.weight_mu, cell.mu): cell for cell in cells}
    body = []
    for level in levels:
        row = [_contrast(by_point[level, mus[0]].nominal_contrast)]
        for mu in mus:
            cell = by_point[level, mu]
            value = _num(f'{cell.gain:+.3f}')
            row.append((f'\\textbf{{{value}}}' if cell.gain < 0 else value) + f' ({cell.weighted_better})')
        body.append(row)
    [per_point] = {cell.graphs for cell in cells}
    [seeds] = {graph.seeds for graph in graphs}
    realisations = len({graph.realisation for graph in graphs})
    overlaps = len({graph.planted_overlap_pct for graph in graphs})

    return table(
        wide=True,
        spec='c' * (1 + len(mus)),
        environment='tabular',
        header_rows=[
            ['', r'\multicolumn{' + str(len(mus)) + r'}{c}{' + header('Mixing parameter \\(\\mu\\)') + '}'],
            [header('Contrast'), *(header(f'{mu:.1f}') for mu in mus)],
        ],
        prologue=[f'\\cmidrule(lr){{2-{1 + len(mus)}}}'],
        body_rows=body,
        caption=(
            r"Accuracy gained by withholding the graph's edge weights from OSLOM, on a weighted planted suite that "
            r'crosses the mixing parameter \(\mu\) of the topology with the contrast of the weights, the mean weight of '
            r'an internal edge over that of an external one. Each cell is the mean paired difference in '
            f'\\(\\Omega\\) over the {per_point} graphs at that point, {_spell(overlaps)} levels of planted overlap in '
            f'{_spell(realisations)} realizations, with each configuration at its best setting (search depth 10/50, '
            f'{_spell(seeds)} seeds). Parentheses give the number of those graphs on which the weighted configuration '
            r'was the more accurate, and bold marks the cells in which it was the more accurate on average. Contrasts '
            r'and mixing parameters are the requested values. The row at a contrast of '
            f'{_contrast((1 - 0.3) / 0.3)} uses the construction of the suite of Table~\\ref{{tab:weight-arms}}.'
        ),
        label='tab:weight-map',
    )


# weights-only suite's channels
WEIGHT_ONLY_CHANNELS = {'two-level': 'Two-valued', 'power law': 'Power law'}

# weights-only suite's columns
WEIGHT_ONLY_COLUMNS = (
    ('two-level', '150-300'),
    ('two-level', '30-100'),
    ('power law', '150-300'),
    ('power law', '30-100'),
)


@comparison_tables.register('tab:weight-only')
def weight_only() -> str:
    """Tabulate each method's recovery of a cover planted only in the weights."""
    methods = {
        method: {(c.weight_mu, c.channel, c.communities): c for c in sources.weight_map('weight-only', method)}
        for method in ('OSLOM', 'Leiden')
    }
    graphs = [g for method in methods for g in sources.weight_map_graphs('weight-only', method)]
    levels = sorted({key[0] for key in methods['OSLOM']})
    body = [
        [
            _contrast((1 - level) / level),
            *(
                _accuracy(methods[method][level, *column].weighted)
                for method in methods
                for column in WEIGHT_ONLY_COLUMNS
            ),
        ]
        for level in levels
    ]
    [per_point] = {cell.graphs for cell in methods['OSLOM'].values()}
    [seeds] = {graph.seeds for graph in graphs}
    realisations = len({graph.realisation for graph in graphs})
    overlaps = len({graph.planted_overlap_pct for graph in graphs})
    span = len(WEIGHT_ONLY_COLUMNS)
    sizes = [header(size.replace('-', '--')) for _, size in WEIGHT_ONLY_COLUMNS]
    channels = [r'\multicolumn{2}{c}{' + header(heading) + '}' for heading in WEIGHT_ONLY_CHANNELS.values()]
    under = ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(span))
    return table(
        wide=True,
        spec='c' * (1 + 2 * span),
        header_rows=[
            [
                '',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('OSLOM') + '}',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Partition baseline') + '}',
            ],
            ['', *channels, *channels],
            [under + header('Contrast'), *sizes, *sizes],
        ],
        prologue=[f'\\cmidrule(lr){{2-{1 + span}}}\\cmidrule(lr){{{2 + span}-{1 + 2 * span}}}'],
        body_rows=body,
        caption=(
            r'Accuracy (\(\Omega\) against the planted cover) of OSLOM and the partition baseline, each given the '
            r'edge weights, on graphs whose communities are planted in the weights alone. Under \tabterm{Two-valued}, '
            r'internal edges carry the printed multiple of the weight of external ones. Under \tabterm{Power law}, the '
            r'weights follow the '
            r'power law of the other weighted suites, and the printed contrast is the requested one. Columns give the '
            f'planted community sizes. Each cell is the mean over the {per_point} graphs at that point, '
            f'{_spell(overlaps)} levels of planted overlap in {_spell(realisations)} realizations, with each method at '
            f'its best setting (OSLOM at search depth 10/50, {_spell(seeds)} seeds).'
        ),
        label='tab:weight-only',
    )


# rows of `tab:partition-ceiling`
CEILING_FAMILIES = {
    'lfr-om2': ('LFR', 'two'),
    'lfr-om3': ('LFR', 'three'),
    'lfr-om4': ('LFR', 'four'),
    'lfr-om5': ('LFR', 'five'),
    'sbm': ('block model', 'two'),
}


def _margin_cell(margin: float, wins: int, graphs: int) -> str:
    return f'\\({margin:+.4f}\\) ({wins}/{graphs})'


@comparison_tables.register('tab:partition-ceiling')
def partition_ceiling() -> str:
    """Tabulate OSLOM's margin beside the best score reachable by a partition and beside its own collapsed covers."""
    general = {(c.suite, c.planted_overlap): (c.margin, c.wins) for c in sources.generalisation()}
    general |= {
        (sources.MULTIPLICITY_SUITES[c.cap], c.planted_overlap): (c.margin['omega'], c.positive['omega'])
        for c in sources.multiplicity_margins()
        if sources.MULTIPLICITY_SUITES[c.cap] in sources.CAP_CEILING_SUITES
    }
    rows: list[list[str]] = []
    columns = 8
    for suite in CEILING_FAMILIES:
        cells = [
            c for c in sources.ceiling_cells(suite, 'omega') if c.stratum == 'detectable' and c.planted_overlap > 0
        ]
        block = []
        for cell in cells:
            margin, wins = general[suite, cell.planted_overlap]
            assert abs(margin - cell.margin) < 1e-9, (suite, cell.planted_overlap)  # noqa: PLR2004
            block.append(
                [
                    _pct(cell.planted_overlap, 0),
                    f'{cell.ceiling:.4f}',
                    f'{cell.leiden:.4f}',
                    f'{cell.oslom:.4f}',
                    _margin_cell(cell.margin, wins, cell.graphs),
                    _margin_cell(cell.collapsed_margin, cell.collapsed_wins, cell.graphs),
                    f'{cell.above_ceiling}/{cell.graphs}',
                ],
            )
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(SUITE_NAMES[suite], block)]
    return table(
        wide=True,
        # narrower padding
        setup=r'\setlength{\tabcolsep}{4pt}',
        spec='l' + 'c' * (columns - 1),
        environment='tabular',
        header_rows=[
            [
                header('Suite'),
                header('Overlap'),
                header('Bound'),
                header(f'{sources.BASELINE} \\(\\Omega\\)'),
                header('OSLOM \\(\\Omega\\)'),
                header('Margin'),
                header('Collapsed'),
                header('Above bound'),
            ],
        ],
        body_rows=rows,
        caption=(
            r'OSLOM against the partition baseline on the graphs with planted overlap at \(\mu \le 0.5\), in ten '
            r'realizations of each planted family, with \(\Omega\) against the planted cover under the matched '
            r'protocol. Suites are named as in Table~\ref{tab:corpora}, and \tabterm{Overlap} is the '
            r'percentage of nodes planted in more than one community. \tabterm{Bound} is the best score of the planted '
            r'cover '
            r'collapsed to a partition in four ways, with each overlapping node kept in the community holding most of '
            r'its edges, in its largest, in its smallest, or in one of 100 uniform choices. It is a lower bound on the '
            r'best score a partition can reach. \tabterm{Margin} is the mean paired difference between OSLOM and the '
            r'baseline, with the number of graphs on which it was positive in parentheses. \tabterm{Collapsed} '
            r"is the same margin for OSLOM's covers with each node kept in the community holding most of its "
            r'edges and the setting re-selected. The last column counts the graphs on which '
            r'OSLOM scored above the bound.'
        ),
        label='tab:partition-ceiling',
    )
