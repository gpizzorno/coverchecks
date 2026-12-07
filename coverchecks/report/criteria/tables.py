"""Module generating the criteria paper's tables."""

from __future__ import annotations

from research_helpers.build import TABLES
from research_helpers.latex import header, table

from coverchecks.report import sources
from coverchecks.report.common import (
    ARM_LABELS,
    BOTTOM,
    FULL,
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
    _resolved_cell,
    _rule,
    _spell,
    _thousands,
    _weight_arms,
    corpus_cell,
)

# the paper's float layout
CRITERIA_PLACEMENT: dict[str, tuple[str, str]] = {
    'tab:collapse-rules': (FULL, BOTTOM),
    'tab:corpora': (FULL, TBP),  # tabularx
    'tab:peaks-at-truth': (WRAP, RIGHT),
    'tab:granularity-dose': (FULL, TBP),
    'tab:eq-checks': (FULL, TBP),
    'tab:resolution-limits': (WRAP, RIGHT),
    'tab:cover-shape': (FULL, TBP),
    'tab:realdata-planted': (FULL, TBP),
    'tab:planted-battery': (FULL, BOTTOM),
    'tab:weight-families': (FULL, TBP),
    'tab:shape-drivers': (FULL, TBP),  # tabularx
    'tab:consensus': (FULL, TBP),
    'tab:consensus-transfer': (WRAP, RIGHT),
    'tab:consensus-planted': (FULL, TBP),
    'tab:selection-protocol': (FULL, BOTTOM),
    'tab:weight-arms': (WRAP, RIGHT),
    'tab:blind-battery': (FULL, BOTTOM),
    'tab:enron-hubs': (FULL, BOTTOM),
    'tab:coarseness': (FULL, BOTTOM),
    'tab:hub-depth': (FULL, TBP),
    'tab:index-margin': (FULL, BOTTOM),
}

criteria_tables = PlacedRegistry(TABLES, CRITERIA_PLACEMENT)

# measure labels
MEASURE_LABELS = {'Q_ov': 'Q_{ov}', 'Q_dwo': 'Q_{dwo}', 'DQ': 'Q_{d}', 'LQ': 'Q_{lr}'}


def measure_label(measure: str) -> str:
    """Return the maths-mode label for a measure name."""
    return MEASURE_LABELS[measure]


def _margin(ring: sources.Ring, measure: str) -> str:
    """Render one resolution-limit margin, in bold where the measure has failed."""
    if not ring.holds[measure] and not ring.fails[measure]:
        return '---'
    value = _num(f'{ring.margin[measure]:+.4f}')
    return f'\\textbf{{{value}}}' if ring.fails[measure] else value


def _remath(label: str) -> str:
    r"""Re-set a label stored as inline maths, `\(X\)`, through `_math`, and return any other label unchanged."""
    return _math(label[2:-2]) if label.startswith('\\(') and label.endswith('\\)') else label


@criteria_tables.register('tab:corpora')
def corpora() -> str:
    """Describe the datasets used by the paper."""
    return _corpora('criteria')


@criteria_tables.register('tab:peaks-at-truth')
def peaks_at_truth() -> str:
    """Report whether each quality measure takes its maximum at the reference cover."""
    ladders = sources.ladders('quality_validation.json', partitions_only=True)
    graphs = ladders[0].graphs
    rows = [
        [
            _math(measure_label(ladder.measure)),
            f'{ladder.peaks}/{ladder.graphs}',
            _num(f'{ladder.median_score_gap:+.4f}'),
            str(ladder.median_peak_k),
        ]
        for ladder in ladders
    ]
    return table(
        spec='Xccc',
        environment='tabularx',
        header_rows=[
            [
                header('Measure'),
                header('Peaks'),
                header('Gap'),
                header('Peak ' + _math('k')),
            ],
        ],
        body_rows=rows,
        caption=(
            f'Whether each quality measure attained its maximum at the planted cover on the merge and random-split '
            f'ladders, over the {_spell(graphs)} partition graphs of the main suite. \\tabterm{{Peaks}} counts the graphs '
            f'on which it did. \\tabterm{{Gap}} is the median amount by which the best rival on either ladder outscored the '
            f'planted cover, '
            f'negative where the planted cover scored highest. \\tabterm{{Peak \\(k\\)}} is the median number of '
            f'communities at '
            f'the maximum over the planted cover and the merge ladder, against a planted median of '
            f'{ladders[0].median_true_k}.'
        ),
        label='tab:peaks-at-truth',
    )


@criteria_tables.register('tab:resolution-limits')
def resolution_limits() -> str:
    """Tabulate each measure's onset of preference for a pairwise-merged ring of cliques over the reference cover."""
    rings = sources.resolution_limits()
    rows = [
        [
            str(ring.n_cliques),
            _thousands(ring.n_nodes),
            *(_margin(ring, measure) for measure in sources.MEASURES),
        ]
        for ring in rings
    ]
    return table(
        spec='c' * (2 + len(sources.MEASURES)),
        wide=True,
        environment='tabular',
        header_rows=[
            [
                header('Cliques'),
                header('Nodes'),
                *(header(_math(measure_label(m))) for m in sources.MEASURES),
            ],
        ],
        body_rows=rows,
        caption=(
            'Resolution-limit behaviour on a ring of four-node cliques joined by single reciprocal edges. Each '
            "cell is the score of the cover that fuses adjacent cliques in pairs minus the planted cover's, set in "
            'bold where positive. A dash marks an exact tie.'
        ),
        label='tab:resolution-limits',
    )


# the interval printed by `tab:consensus`
# stream bootstrap instead of Student's t over the dependent pairs
CONSENSUS_INTERVAL = 'stream'


@criteria_tables.register('tab:consensus')
def consensus() -> str:
    """Tabulate consensus stability against run count."""
    taus = (0.5, 0.7)
    curves = {tau: {cell.n_runs: cell for cell in sources.consensus_curve(tau)} for tau in taus}
    run_counts = sorted(curves[taus[0]])
    streams = {cell.streams for curve in curves.values() for cell in curve.values()}
    if len(streams) != 1:
        msg = f'the caption states one stream count, and the cells have {sorted(streams)}'
        raise ValueError(msg)
    n_streams = streams.pop()
    # built outside the f-strings below (Python 3.11 does not allow a backslash inside an f-string expression)
    tau_headers = [header(_math(f'\\tau = {tau}')) for tau in taus]
    omega, interval, overlap = header(_math('\\Omega')), header('95\\% interval'), header('Overlap')

    rows = []
    for n_runs in run_counts:
        row = [_thousands(n_runs)]
        for tau in taus:
            cell = curves[tau][n_runs]
            low, high = cell.interval(CONSENSUS_INTERVAL)
            row += [f'{cell.omega:.4f}', f'{low:.4f}--{high:.4f}', _pct(cell.overlap_pct, 2)]  # as tab:cover-shape
        rows.append(row)

    return table(
        wide=True,
        spec='c' + 'ccc' * len(taus),
        header_rows=[
            ['', *(r'\multicolumn{3}{c}{' + cell + '}' for cell in tau_headers)],
            [header('Runs'), *(cell for _ in taus for cell in (omega, interval, overlap))],
        ],
        prologue=[
            r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
        ],
        body_rows=rows,
        caption=(
            f'Agreement between {_spell(n_streams)} consensus streams of OSLOM on the \\corpus{{Advogato}} '
            r'trust network by number of input runs, at two co-association thresholds (\(\tau = 0.5\) left, '
            r'\(\tau = 0.7\) right). \(\Omega\) is the mean over the '
            f'{_spell(n_streams * (n_streams - 1) // 2)} pairs of streams, with a 95 percent percentile interval from '
            r'resampling the streams, and \tabterm{Overlap} is the share of nodes placed in more than one community, averaged '
            r'over the streams.'
        ),
        label='tab:consensus',
    )


@criteria_tables.register('tab:cover-shape')
def cover_shape() -> str:
    """Describe the covers returned by each method configuration."""
    return _cover_shape('criteria')


def _rho_cell(rho: float, p: float | None) -> str:
    """Format a coefficient."""
    text = _num(f'{rho:+.2f}')
    return f'\\textbf{{{text}}}' if p is not None and p < 0.05 else text  # noqa: PLR2004


# shape quantities in `tab:shape-drivers`
SHAPE_LABELS = {
    'Communities above the size floor per 1,000 nodes': _math('k_{\\ge 20}') + ' per 1,000 nodes',
    'All communities per 1,000 nodes': _math('k') + ' per 1,000 nodes',
    'Very small communities \\%': 'Very small communities (' + _math('d') + ')',
    'Overlap \\%': 'Overlap (' + _math('o') + ')',
    'Largest community, share of nodes': "Largest community's share of nodes",
    '\\(Q_{ov}\\)': _math('Q_{ov}'),
}

# instruments for the table's first column
SHAPE_PANELS = {'omega': 'Stability, ' + _math('\\Omega'), 'q_ov': _math('Q_{ov}')}


@criteria_tables.register('tab:shape-drivers')
def shape_drivers() -> str:
    """Tabulate the rank correlations between cover shape and the two reference-free instruments."""
    drivers = sources.shape_drivers()
    slices = ('pooled', 'OSLOM', 'SLPA', 'ego-splitting', 'CD-DAWN')
    # bold is set by the exact within-block permutation p, not the naive Spearman p
    # within one method no p can reach 0.05
    exact = {(row.quantity, row.instrument): row for row in sources.shape_permutations()}

    # two stacked panels, one per instrument
    # the agreement row (quantity `\(Q_{ov}\)`, scored under Omega only) closes the first panel
    def panel(instrument: str) -> list[list[str]]:
        rows = []
        for driver in drivers:
            if instrument not in driver.rho:
                continue
            pooled = exact[driver.quantity, instrument]
            assert abs(pooled.rho - driver.rho[instrument]['pooled'][0]) < 1e-12  # noqa: PLR2004
            rows.append(
                [
                    SHAPE_LABELS.get(driver.quantity, driver.quantity),
                    *(
                        _rho_cell(driver.rho[instrument][s][0], pooled.exact_p if s == 'pooled' else None)
                        for s in slices
                    ),
                ],
            )
        return rows

    def labelled(instrument: str) -> list[list[str]]:
        """Return one panel, with the instrument upright in the first column."""
        rows = panel(instrument)
        upright = f'\\rotatebox[origin=c]{{90}}{{{SHAPE_PANELS[instrument]}}}'
        return _grouped_rows(upright, rows)

    by_label = {d.quantity: d for d in drivers}
    methods = slices[1:]
    agreement = by_label[sources.SHAPE_QUANTITIES[-1][0]].rho['omega']
    assert all(row.exact_p >= 0.05 for row in exact.values()), 'a coefficient is bold: define bold'  # noqa: PLR2004
    n_pooled, n_each = agreement['pooled'][2], agreement['OSLOM'][2]
    body = [*labelled('omega'), _rule(2 + len(slices)), *labelled('q_ov')]
    return table(
        wide=True,
        # room either side of the upright panel labels
        spec='@{\\hspace{10pt}}l@{\\hspace{18pt}}X' + 'c' * len(slices),
        environment='tabularx',
        header_rows=[
            [
                '',
                header('Shape of the cover'),
                *(
                    header(f'{s[0].upper()}{s[1:]} ({n})')
                    for s, n in (('pooled', n_pooled), *((m, n_each) for m in methods))
                ),
            ],
        ],
        body_rows=body,
        caption=(
            r'Spearman rank correlations between the shape of each cover and two reference-free diagnostics, stability '
            f'and \\(Q_{{ov}}\\), over the {_spell(n_pooled)} configurations of Table~\\ref{{tab:cover-shape}}, pooled '
            f'and within each method ({_spell(n_each)} configurations each). The last row of the first panel is the '
            r'correlation between the two diagnostics.'
        ),
        label='tab:shape-drivers',
    )


@criteria_tables.register('tab:selection-protocol')
def selection_protocol() -> str:
    """Measure each method's gain from an unmatched selection protocol."""
    rows = sorted(sources.protocol_gap(), key=lambda row: _method_rank(row.method))
    readings = {row.method: row for row in sources.protocol_scores('lfr-om2')}
    for row in rows:
        assert abs(readings[row.method].means['oracle'] - row.matched) < 1e-12, row.method  # noqa: PLR2004
    body = [
        [
            f'{row.method} (baseline)' if row.method == sources.BASELINE else row.method,
            f'{row.runs:.0f}',
            f'{row.matched:.4f}',
            *(
                f'{readings[row.method].means[protocol]:.4f}'
                for protocol in ('heldout_graph', 'default', 'median_setting')
            ),
            f'{row.unmatched:.4f}',
            _num(f'{row.inflation:+.4f}'),
        ]
        for row in rows
    ]
    return table(
        wide=True,
        spec='l' + 'c' * 7,
        header_rows=[
            [
                header('Method'),
                header('Runs per graph'),
                header('Matched'),
                header('Held out'),
                header('Default'),
                header('Median'),
                header('Unmatched'),
                header('Inflation'),
            ],
        ],
        body_rows=body,
        caption=(
            r'The same runs reduced to one score per graph in several ways, as mean \(\Omega\) against the '
            r'planted cover over the whole main suite. The matched protocol, used throughout, takes the mean over '
            r'seeds first and the maximum over settings second. \tabterm{Held out} scores each graph at the setting '
            r"that is best on average over the suite's graphs at other parameter sets, \tabterm{Default} is the "
            r"method's documented setting (for SLPA, whose size-shaping stage has no published default, a threshold of "
            r'0.1 and a lower size threshold of ten), and \tabterm{Median} is the median over settings. The unmatched '
            r'protocol takes the maximum over every single run, seeds and settings pooled, and \tabterm{Inflation} is '
            r'the unmatched score minus the matched one.'
        ),
        label='tab:selection-protocol',
    )


# sweep thresholds
TRANSFER_TAUS = (0.5, 0.7)


@criteria_tables.register('tab:consensus-transfer')
def consensus_transfer() -> str:
    """Compare the consensus curves of two unrelated directed graphs at shared run counts, at both thresholds."""
    corpora = list(sources.CONSENSUS_TRANSFER_CORPORA)
    if len(corpora) != 2:  # noqa: PLR2004
        msg = f'the caption names two graphs, and {len(corpora)} corpora are listed'
        raise ValueError(msg)
    curves = {
        (tau, corpus): {cell.n_runs: cell for cell in sources.consensus_curve(tau, corpus)}
        for tau in TRANSFER_TAUS
        for corpus in corpora
    }
    shared = sorted(set.intersection(*(set(curve) for curve in curves.values())))
    streams = {curve[n].streams for curve in curves.values() for n in shared}
    if len(streams) != 1:
        msg = f'the caption states one stream count, and the cells have {sorted(streams)}'
        raise ValueError(msg)
    n_streams = streams.pop()
    rows = [
        [
            _thousands(n_runs),
            *(f'{curves[tau, corpus][n_runs].omega:.3f}' for tau in TRANSFER_TAUS for corpus in corpora),
        ]
        for n_runs in shared
    ]
    tau_headers = [header(_math(f'\\tau = {tau}')) for tau in TRANSFER_TAUS]
    return table(
        spec='c' * (1 + len(corpora) * len(TRANSFER_TAUS)),
        environment='tabular',
        header_rows=[
            ['', *(f'\\multicolumn{{{len(corpora)}}}{{c}}{{' + cell + '}' for cell in tau_headers)],
            [header('Runs'), *(header(corpus_cell(corpus)) for _ in TRANSFER_TAUS for corpus in corpora)],
        ],
        prologue=[r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}'],
        body_rows=rows,
        caption=(
            f'Agreement between {_spell(n_streams)} consensus streams of OSLOM on \\corpus{{Advogato}} and '
            r'\corpus{Enron} at two co-association thresholds, over the run counts at which both were swept. Each cell '
            r'is the mean \(\Omega\) over the '
            f'{_spell(n_streams * (n_streams - 1) // 2)} pairs of streams.'
        ),
        label='tab:consensus-transfer',
    )


@criteria_tables.register('tab:consensus-planted')
def consensus_planted() -> str:
    """Tabulate consensus agreement beside accuracy on the planted graphs, by run count and threshold."""
    graphs = sources.CONSENSUS_PLANTED
    cells = {}
    for mu, corpus in graphs.items():
        for tau in TRANSFER_TAUS:
            accuracy = {s.n_runs: s for s in sources.consensus_streams(corpus, tau)}
            for cell in sources.consensus_curve(tau, corpus):
                cells[mu, tau, cell.n_runs] = (cell, accuracy[cell.n_runs])
    run_counts = sorted({n for _, _, n in cells})
    streams = {cell.streams for cell, _ in cells.values()} | {s.streams for _, s in cells.values()}
    if len(streams) != 1:
        msg = f'the caption states one stream count, and the cells have {sorted(streams)}'
        raise ValueError(msg)
    rows = [
        [
            _thousands(n),
            *(
                value
                for mu in graphs
                for tau in TRANSFER_TAUS
                for value in (f'{cells[mu, tau, n][0].omega:.3f}', f'{cells[mu, tau, n][1].accuracy:.3f}')
            ),
        ]
        for n in run_counts
    ]
    width = 2 * len(TRANSFER_TAUS)
    groups = ''.join(f'\\cmidrule(lr){{{2 + width * i}-{1 + width * (i + 1)}}}' for i in range(len(graphs)))
    pairs = ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(graphs) * len(TRANSFER_TAUS)))
    return table(
        wide=True,
        # wider gap between the three graphs' blocks
        spec='c' + ''.join(('@{\\hspace{10pt}}' if i else '') + 'c' * width for i in range(len(graphs))),
        header_rows=[
            ['', *(f'\\multicolumn{{{width}}}{{c}}{{' + header(_math(f'\\mu = {mu}')) + '}' for mu in graphs)],
            [
                '',
                *(
                    r'\multicolumn{2}{c}{' + header(_math(f'\\tau = {tau}')) + '}'
                    for _ in graphs
                    for tau in TRANSFER_TAUS
                ),
            ],
            [
                pairs + header('Runs'),
                *(cell for _ in range(len(graphs) * len(TRANSFER_TAUS)) for cell in (header('Agr.'), header('Acc.'))),
            ],
        ],
        prologue=[groups],
        body_rows=rows,
        caption=(
            f'Consensus clustering of OSLOM on three planted LFR graphs with 30 percent overlap, by number of input '
            f'runs, at two co-association thresholds. \\tabterm{{Agr.}} is the agreement between '
            f'{_spell(streams.pop())} consensus streams, their mean pairwise \\(\\Omega\\), and \\tabterm{{Acc.}} is the '
            r'accuracy of each stream, '
            r'its \(\Omega\) against the planted cover, averaged over the streams.'
        ),
        label='tab:consensus-planted',
    )


# reference-free diagnostics
BLIND_MEASURES = (
    ('omega', '\\Omega'),
    ('onmi', '\\text{NMI}_{\\max}'),
    ('q_ov', 'Q_{ov}'),
    ('q_dwo_w', 'Q_{dwo}'),
)

# each diagnostic column's key in `c3_controls.json`'s paired differences
BLIND_DIFFERENCES = {'omega': 'omega', 'onmi': 'onmi_max', 'q_ov': 'q_ov', 'q_dwo_w': 'q_dwo_w'}


@criteria_tables.register('tab:blind-battery')
def blind_battery() -> str:
    """Report every measure available without a reference."""
    shapes = [s for s in sources.cover_shapes() if s.method == 'OSLOM' and 'Enron' in s.corpus]
    missing = [f'{s.corpus} {s.arm}' for s in shapes if s.q_dwo_w is None]
    if missing:
        msg = f'no dwo_modularity_w recorded for {", ".join(missing)}. Merge the PD12 re-runs first'
        raise sources.MissingResultError(msg)
    corpora = list(dict.fromkeys(s.corpus for s in shapes))

    rows = []
    for corpus in corpora:
        arms = [s for s in shapes if s.corpus == corpus]
        # bold marks the configuration preferred by a paired seed bootstrap
        versus = sources.weight_view(corpus, 'oslom', 'real').versus_unweighted or {}
        best = {}
        for field, _ in BLIND_MEASURES:
            difference, low, high = versus[BLIND_DIFFERENCES[field]]
            best[field] = None if low <= 0 <= high else 'weighted' if difference > 0 else 'unweighted'
        block = []
        for shape in arms:
            cells = []
            for field, _ in BLIND_MEASURES:
                value = getattr(shape, field)
                text = '---' if value is None else f'{value:.3f}'
                cells.append(f'\\textbf{{{text}}}' if best[field] == shape.arm else text)
            block.append([ARM_LABELS[shape.arm], *cells, _pct(shape.overlap_pct, 2)])
        label = corpus_cell(sources.printed_name(corpus))
        rows += [*([_rule(3 + len(BLIND_MEASURES))] if rows else []), *_grouped_rows(label, block)]

    [seeds] = {shape.n_seeds for shape in shapes}
    assert seeds is not None
    return table(
        wide=True,
        spec='ll' + 'c' * (len(BLIND_MEASURES) + 1),
        header_rows=[
            [
                header('Dataset'),
                header('Weights'),
                *(header(_math(label)) for _, label in BLIND_MEASURES),
                header('Overlap'),
            ],
        ],
        body_rows=rows,
        caption=(
            f'The {_spell(len(BLIND_MEASURES))} reference-free diagnostics for OSLOM with and without the '
            r"graph's edge weights, on the internal and the unrestricted \corpus{Enron} graph, each the mean over "
            f'{_spell(seeds)}'
            r' seeds. \tabterm{Overlap} is the fraction of nodes placed in more than one community. The better value of each '
            r'pair is set in bold where a bootstrap that resamples the seeds the two configurations share resolved '
            r"the difference at 95 percent. \(Q_{dwo}\) is scored on the graph's own weights for both configurations."
        ),
        label='tab:blind-battery',
    )


@criteria_tables.register('tab:planted-battery')
def planted_battery() -> str:
    """Count the diagnostics where accuracy is known, on the weighted suite for OSLOM with and without weights."""
    pairs = sources.planted_battery()
    rows_by = sources.planted_battery_rows(pairs)
    setting = sources.ENRON_SETTING
    [seeds] = {pair.seeds for pair in pairs}
    graphs = len({pair.graph for pair in pairs})
    realisations = len({pair.realisation for pair in pairs})
    body = [
        [
            'All' if row.planted_overlap_pct is None else _pct(row.planted_overlap_pct, 0),
            str(row.graphs),
            str(row.unweighted_better),
            str(row.coarser),
            *(str(row.against[index]) for index in sources.PLANTED_BATTERY_INDICES),
        ]
        for row in rows_by
    ]
    span = len(sources.PLANTED_BATTERY_INDICES)
    return table(
        # spans both columns
        wide=True,
        spec='c' * (4 + span),
        environment='tabular',
        header_rows=[
            [
                '',
                '',
                '',
                '',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Prefer \\texttt{-w}') + '}',
            ],
            [
                header('Planted overlap'),
                header('Graphs'),
                header('\\texttt{-uw} more accurate'),
                header('Of which less resolved'),  # the effective community count
                *(header(_math(label)) for _, label in BLIND_MEASURES),
            ],
        ],
        prologue=[f'\\cmidrule(lr){{5-{4 + span}}}'],
        body_rows=body,
        caption=(
            r'The reference-free diagnostics of Table~\ref{tab:blind-battery} on the weighted planted suite, for OSLOM '
            r"with and without the graph's edge weights at the setting used on "
            f'\\corpus{{Enron}} (threshold {setting["threshold"]:g}, coverage {setting["coverage"]:g}, search depth '
            f'{setting["runs"]:.0f}/{setting["higher_runs"]:.0f}) and {seeds} seeds, on the {graphs} graphs '
            f'in {_spell(realisations)} realizations each. At each level of planted overlap, the table counts the '
            r'realizations on which the unweighted configuration was the more accurate. Of those, it counts the ones '
            r'on which the weighted configuration was also the less resolved, by the effective community count of '
            r'Section~\ref{sec:discussion-composition}, and the less overlapping, and the ones on which each '
            r'diagnostic preferred the weighted configuration. \(Q_{dwo}\) is read on '
            r"the graph's own weights, as on \corpus{Enron}."
        ),
        label='tab:planted-battery',
    )


# weight families
WEIGHT_FAMILY_LABELS = {'power law': 'Power law', 'Enron': 'Enron', 'Advogato': 'Advogato'}


def _change(value: float) -> str:
    """Format a mean change in Omega to three places, signed, with a zero printed unsigned."""
    text = f'{value:+.3f}'
    return '0.000' if text in ('-0.000', '+0.000') else _num(text)


@criteria_tables.register('tab:weight-families')
def weight_families() -> str:
    """Tabulate the diagnostics and their controls on three kinds of planted weight on one topology."""
    rows = sources.weight_family_rows()
    stability, quality = ('omega',), ('q_ov', 'q_dwo_w')
    labels = dict(BLIND_MEASURES)
    gain = sources.enron_stability_gain()
    pairs = sources.realistic_battery('power law')
    [seeds] = {pair.seeds for pair in pairs}
    realisations = len({pair.realisation for pair in pairs})
    graphs = len({pair.graph for pair in pairs})
    span = len(stability) + len(quality)
    columns = 11 + span
    body: list[list[str]] = []
    for family in dict.fromkeys(row.family for row in rows):
        block = [
            [
                '---' if family == 'power law' else f'{row.tilt:.1f}',
                f'{row.contrast[0]:.2f}--{row.contrast[1]:.2f}',
                str(row.unweighted_better),
                str(row.weighted_better),
                f'{row.gain:.4f}',
                *(str(row.against[index]) for index in (*stability, *quality)),
                *(_change(row.stability_change[arm]) for arm in ('weighted', 'constant', 'permuted')),
                f'{row.stability_gains:,}/{row.cells:,}',
                str(row.stability_gains_right),
            ]
            for row in rows
            if row.family == family
        ]
        body += [*([_rule(columns)] if body else []), *_grouped_rows(corpus_cell(WEIGHT_FAMILY_LABELS[family]), block)]
    return table(
        wide=True,
        spec='lcl' + 'c' * (columns - 3),
        environment='tabular',
        setup=r'\setlength{\tabcolsep}{3.5pt}',
        header_rows=[
            [
                '',
                '',
                '',
                r'\multicolumn{2}{c}{' + header('More accurate') + '}',
                '',
                r'\multicolumn{' + str(span) + r'}{c}{' + header('Prefer \\texttt{-w}') + '}',
                r'\multicolumn{3}{c}{' + header('Change in ' + _math('\\Omega')) + '}',
                r'\multicolumn{2}{c}{' + header('Gains ' + _math(f'\\ge {gain:.3f}')) + '}',
            ],
            [
                header('Weights from'),
                header('Tilt'),
                header('Contrast'),
                header('\\texttt{-uw}'),
                header('\\texttt{-w}'),
                header('Gain'),
                *(header(_math(labels[index])) for index in (*stability, *quality)),
                header('Own'),
                header('Const.'),
                header('Perm.'),
                header('Cells'),
                header('\\texttt{-w} better'),
            ],
        ],
        prologue=[
            r'\cmidrule(lr){4-5}'
            f'\\cmidrule(lr){{7-{6 + span}}}'
            f'\\cmidrule(lr){{{7 + span}-{9 + span}}}\\cmidrule(lr){{{10 + span}-{11 + span}}}',
        ],
        body_rows=body,
        caption=(
            r'The diagnostics of Table~\ref{tab:planted-battery} under three kinds of edge weight, on the same '
            f'{graphs} planted graphs in {_spell(realisations)} realizations each, at {seeds} seeds: the power law '
            r"of the weighted planted suite, and weights drawn from \corpus{Enron}'s and \corpus{Advogato}'s own. "
            r'\tabterm{Tilt} is the probability that an edge is given the weight that runs against its community, from '
            r'0 (every weight follows the planted communities) to 0.5 (none does), and the power law has none. '
            r'\tabterm{Contrast} is the realized ratio of the mean internal to the mean external edge weight. At the '
            r'setting used on \corpus{Enron}, \tabterm{More accurate} counts the realizations on which each '
            r'configuration was the more accurate, and \tabterm{Gain} is the mean accuracy gained by withholding the '
            r'weights. \tabterm{Prefer \texttt{-w}} counts, amongst the realizations on which the unweighted '
            r'configuration was the more accurate, those on which each diagnostic preferred the weighted one. '
            r'\tabterm{Change in \(\Omega\)} is the mean change in stability from the unweighted configuration when the '
            r"weighted code path read the graph's own weights (\tabterm{Own}), constant weights (\tabterm{Const.}), and "
            r'weights permuted across edges (\tabterm{Perm.}, the mean of five permutations). Over every setting at '
            r'both search depths, \tabterm{Cells} '
            f'counts those in which the weighted configuration was the more stable by at least {gain:.3f}, the gain on '
            r'\corpus{Enron}, amongst the cells whose configurations differed in accuracy, and \tabterm{\texttt{-w} better} '
            r'counts those of them in which it was also the more accurate.'
        ),
        label='tab:weight-families',
    )


@criteria_tables.register('tab:hub-depth')
def hub_depth() -> str:
    """Report the hub-removal comparison at every search depth measured, paired on the seeds."""
    effects = sources.hub_depth_effects()
    depths = sources.hub_depths()
    quantities = [quantity for quantity, *_ in sources.DEPTH_QUANTITIES]
    rows = []
    for depth in depths:
        at = {e.quantity: e for e in effects if e.depth == depth}
        omega = at[quantities[0]]
        debris = at[r'Very small communities \%']
        rows.append(
            [
                f'{depth}',
                f'{omega.baseline:.3f}',
                _pct(debris.baseline),
                f'{omega.rule:.3f}',
                *(_resolved_cell(at[q].difference, at[q].direction, at[q].places) for q in quantities),
            ],
        )
    arms = sources.hub_arms(sources.HUB_DEPTH_FILES[depths[0]])
    seeds = arms[0].n_seeds
    return table(
        wide=True,
        spec='l' + 'c' * (3 + len(quantities)),
        environment='tabular',
        header_rows=[
            [
                '',
                r'\multicolumn{2}{c}{' + header('Hub in place') + '}',
                header('Hub removed'),
                r'\multicolumn{'
                + str(len(quantities))
                + r'}{c}{'
                + header('Removing the hub, paired difference')
                + '}',
            ],
            [
                header('Search depth'),
                header(_math('\\Omega')),
                header('Very small'),
                header(_math('\\Omega')),
                *(header(_remath(q.replace('Very small communities', 'Very small'))) for q in quantities),
            ],
        ],
        prologue=[r'\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-' + str(4 + len(quantities)) + '}'],
        body_rows=rows,
        caption=(
            r'Stability and cover shape on the internal \corpus{Enron} graph with a connector hub in place and with it '
            f"removed before detection, at {_spell(len(depths))} of OSLOM's search depths (\\texttt{{-r}}/\\texttt{{-hr}}), on "
            f'the same node at the same {seeds} seeds. A connector hub is a node adjacent to at least half of all '
            f'communities but placed in only one, and \\tabterm{{Very small}} communities have '
            f'{_spell(sources.DEBRIS_SIZE)} or '
            r'fewer members. Each difference is paired over a bootstrap of the shared seeds, in percentage points for '
            r'the two shares, and set in bold where its 95 percent interval excludes zero.'
        ),
        label='tab:hub-depth',
    )


@criteria_tables.register('tab:index-margin')
def index_margin() -> str:
    """Tabulate the margin under all three accuracy indices."""
    cells = sources.index_margins()
    indices = list(sources.MARGIN_INDICES)
    columns = 2 + len(indices)
    rows: list[list[str]] = []
    for suite in dict.fromkeys(cell.suite for cell in cells):
        block = []
        for cell in cells:
            if cell.suite != suite or cell.index != indices[0]:
                continue
            at = {c.index: c for c in cells if c.suite == suite and c.planted_overlap == cell.planted_overlap}
            block.append(
                [
                    _pct(cell.planted_overlap, 0),
                    *(_num(f'{at[index].margin:+.4f} ({at[index].positive}/{at[index].graphs})') for index in indices),
                ],
            )
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(sources.MARGIN_SUITES[suite], block)]

    return table(
        wide=True,
        spec='l' + 'c' * (1 + len(indices)),
        header_rows=[
            [header('Suite'), header('Planted overlap')]
            + [header(_remath(sources.MARGIN_INDICES[index])) for index in indices],
        ],
        body_rows=rows,
        caption=(
            "OSLOM's margin over the partition baseline under each of the three indices of "
            r'Section~\ref{sec:accuracy}, on the graphs at \(\mu \le 0.5\), paired graph by graph over ten '
            r'realizations of each suite, at '
            r'the setting \(\Omega\) selects. Parentheses give the number of graphs on which the '
            'margin was positive. Margins may be compared down a column and counts across a row, but margins may '
            'not be compared across columns, since the three indices do not share a scale.'
        ),
        label='tab:index-margin',
    )


@criteria_tables.register('tab:weight-arms')
def weight_arms() -> str:
    """Tabulate both methods on the weighted suite, each with and without the graph's edge weights."""
    return _weight_arms()


# the hub table's columns
HUB_COLUMNS = (('OSLOM', 'unweighted'), ('OSLOM', 'weighted'), ('SLPA', 'unweighted'), ('SLPA', 'weighted'))

# domain to be stripped from every node name
HUB_DOMAIN = '@enron.com'


@criteria_tables.register('tab:enron-hubs')
def enron_hubs() -> str:
    """Report each method configuration's placement of the highest-degree nodes of the email network."""
    hubs = sources.hub_placements()
    placed = {(hub.method, hub.arm, hub.node): hub for hub in hubs}
    order = [hub for hub in hubs if (hub.method, hub.arm) == HUB_COLUMNS[0]]
    corpus = order[0].corpus

    rows = []
    for hub in order:
        if not hub.node.endswith(HUB_DOMAIN):
            msg = f'{hub.node!r} is not an internal address. The name column would be misleading'
            raise ValueError(msg)
        cells = []
        for column in HUB_COLUMNS:
            other = placed[(*column, hub.node)]
            cells.append(f'{_thousands(other.largest)} ({other.memberships})')
        rows.append([hub.node.removesuffix(HUB_DOMAIN), _thousands(hub.degree), *cells])

    if corpus != 'Enron (internal)':
        msg = f'the caption names the internal Enron graph, but the hubs are from {corpus!r}'
        raise ValueError(msg)
    return table(
        wide=True,
        spec='l' + 'c' * (1 + len(HUB_COLUMNS)),
        header_rows=[
            [
                '',
                '',
                *(r'\multicolumn{2}{c}{' + header(method) + '}' for method in dict.fromkeys(m for m, _ in HUB_COLUMNS)),
            ],
            [
                header('Node'),
                header('Degree'),
                *(header(ARM_LABELS[arm]) for _, arm in HUB_COLUMNS),
            ],
        ],
        prologue=[r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}'],
        body_rows=rows,
        caption=(
            f'Placement of the {_spell(len(order))} highest-degree nodes of the internal \\corpus{{Enron}} graph, '
            r"by method and weight configuration, in each configuration's first-seed cover. \tabterm{Degree} is the number of "
            r'distinct neighbours in either direction. Each cell gives the size of the largest '
            r'community holding the node and, in parentheses, the number of communities in which '
            r'it was placed.'
        ),
        label='tab:enron-hubs',
    )


# shared cell formats for the ladder tables
def _k_cell(cell: sources.FailureCell) -> str:
    if cell.preferred_k_low == cell.preferred_k_high:
        return str(cell.preferred_k)
    return f'{cell.preferred_k} ({cell.preferred_k_low}--{cell.preferred_k_high})'


# granularity sweep at ten draws per target
GRANULARITY_LABELS = {
    'published': 'venues (published, 3 per target)',
    'venues': 'venues',
    'partition': 'partition',
}


@criteria_tables.register('tab:granularity-dose')
def granularity_dose() -> str:
    """Tabulate Q_ov's score gap over the reference against the damping, beside Q_d, at every granularity."""
    columns = 10
    rows: list[list[str]] = []
    for sweep in ('venues', 'partition'):
        defined = sweep == 'partition'
        block = [
            [
                str(cell.target_k),
                str(cell.graphs),
                _scientific_ratio(cell.null_ratio),
                f'{cell.peaks["Q_ov"]}',
                _num(f'{cell.score_gap["Q_ov"]:+.4f}'),
                str(cell.q_ov_preferred_k),
                _num(f'{cell.score_gap["DQ"]:+.4f}') if defined else '---',
                f'{cell.peaks["DQ"]}' if defined else '---',
                _num(f'{cell.score_gap["Q_dwo"]:+.4f}'),
            ]
            for cell in sources.granularity_cells(sweep)
        ]
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(GRANULARITY_LABELS[sweep], block)]
    return table(
        wide=True,
        spec='l' + 'c' * (columns - 1),
        environment='tabular',
        header_rows=[
            [
                header('Reference'),
                header('Target ' + _math('k')),
                header(_math('n')),
                header('Null ratio'),
                header(_math('Q_{ov}') + ' at ref.'),
                header(_math('Q_{ov}') + ' gap'),
                header(_math('Q_{ov}') + ' peak ' + _math('k')),
                header(_math('Q_{d}') + ' gap'),
                header(_math('Q_{d}') + ' at ref.'),
                header(_math('Q_{dwo}') + ' gap'),
            ],
        ],
        body_rows=rows,
        caption=(
            r'The granularity sweep, in which ten distinct \corpus{DBLP} subsamples at each of seven target numbers of '
            r'reference communities (\tabterm{Target \(k\)}) were scored against the venue cover and against the '
            r'partition that keeps each author in one venue. \(n\) is the number of subsamples. \tabterm{Null ratio} is '
            r"the median ratio of the damped null term to Newman's at the reference cover. \tabterm{At ref.} counts the "
            r'graphs on which the reference scored at least as well as every rung of either ladder, \tabterm{gap} is '
            r'the median amount by which the best rung outscored the reference, and \tabterm{peak \(k\)} is the median number '
            r'of communities at the maximum of '
            r'\(Q_{ov}\). \(Q_{d}\) is shown only against the partition, where it is defined.'
        ),
        label='tab:granularity-dose',
    )


def _scientific_ratio(value: float) -> str:
    mantissa, exponent = f'{value:.1e}'.split('e')
    return _math(f'{mantissa}\\times 10^{{{int(exponent)}}}')


# EQ beside Q_ov and Q_dwo on the ladders
EQ_MATHS = {'EQ': 'EQ', 'Q_ov': 'Q_{ov}', 'Q_dwo': 'Q_{dwo}'}

EQ_BLOCKS = (
    ('lfr', 'partition', 'LFR, partition'),
    ('lfr', 'overlapping', 'LFR, overlapping'),
    ('dblp', 'all', 'DBLP'),
)


@criteria_tables.register('tab:eq-checks')
def eq_checks() -> str:
    """Tabulate EQ beside Q_ov and Q_dwo on every ladder of the validation."""
    columns = 9
    rows: list[list[str]] = []
    for family, subset, label in EQ_BLOCKS:
        block = []
        for measure in sources.EQ_MEASURES:
            checks = sources.eq_checks(family, measure, subset)
            [cell] = sources.eq_failure(family, measure, subset, pooled=True)
            n = checks.graphs
            block.append(
                [
                    _math(EQ_MATHS[measure]),
                    str(n),
                    *(
                        '---' if count is None else f'{count}/{n}'  # no count where the ladder was not walked
                        for count in (checks.peaks, checks.random_merges, checks.structural_split, checks.noise)
                    ),
                    _k_cell(cell),
                    _num(f'{cell.score_gap:+.4f}'),
                ],
            )
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(label, block)]
    return table(
        wide=True,
        spec='ll' + 'c' * (columns - 2),
        environment='tabular',
        header_rows=[
            [
                header('Dataset'),
                header('Measure'),
                header(_math('n')),
                header('At ref.'),
                header('Random merges'),
                header('Structural split'),
                header('Noise'),
                header('Peak ' + _math('k')),
                header('Gap'),
            ],
        ],
        body_rows=rows,
        caption=(
            r'The overlapping modularity \(EQ\) of Shen et al.\ on the validation ladders, beside '
            r'\(Q_{ov}\) and \(Q_{dwo}\), on the main suite and on ten distinct \corpus{DBLP} subsamples scored against '
            r"the venue cover. \(EQ\) is computed on each graph's undirected view, and \(n\) is the number of graphs. "
            r'The count columns give the graphs on which the reference cover, planted on the main suite and the venue '
            r'cover on \corpus{DBLP}, scored at least as well as every cover on the named ladder. \tabterm{At ref.} '
            r'combines the merge and random-split ladders, and \tabterm{Random merges} requires it on the ladders of '
            r'all three seeds. \tabterm{Noise} '
            f'counts the graphs on which the mean score over {sources.noise_draw_count()} draws at each level never '
            r'rose as memberships were randomized. \tabterm{Peak \(k\)} is the median number of communities at the '
            r'maximum over the reference cover and the merge ladder, with its range. \tabterm{Gap} is the median amount by '
            r'which the best '
            r'rival on either ladder outscored the reference cover, negative where the reference cover scored highest.'
        ),
        label='tab:eq-checks',
    )


# labels for the collapse rules
COLLAPSE_LABELS = {'first': 'First', 'largest': 'Largest', 'arc_majority': 'Most edges', 'random': 'Random'}

# bands of detected overlap
COLLAPSE_BANDS = {'at most 1': 'at most 1\\%', '1 to 10': '1\\% to 10\\%', 'more than 10': 'more than 10\\%'}


@criteria_tables.register('tab:collapse-rules')
def collapse_rules() -> str:
    """Report how collapsing a cover to one membership per node affects a hard-partition index, under four rules."""
    columns = 4 + len(sources.COLLAPSE_RULES)
    rows: list[list[str]] = []
    for method in ('OSLOM', 'SLPA'):
        block = [
            [
                COLLAPSE_BANDS.get(row.band, row.band),
                _thousands(row.cells),
                _pct(row.overlap_pct),
                *(_num(f'{row.gaps[rule]:+.4f}') for rule in sources.COLLAPSE_RULES),
            ]
            for row in sources.collapse_gaps(method)
        ]
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(method, block)]
    return table(
        wide=True,
        spec='ll' + 'c' * (columns - 2),
        environment='tabular',
        header_rows=[
            [
                header('Method'),
                header('Detected overlap'),
                header('Cells'),
                header('Mean'),
                *(header(COLLAPSE_LABELS[rule]) for rule in sources.COLLAPSE_RULES),
            ],
        ],
        body_rows=rows,
        caption=(
            r'Stability under \(\Omega\) minus stability under the Adjusted Rand index on the same covers of the '
            r'main suite, by range of detected overlap. The Adjusted Rand index is computed after collapsing each '
            r'node to one of its communities by four rules: the first membership listed, its largest community, the '
            r'community holding most of its edges, and a uniform choice (mean of 20 draws). Every setting of '
            r'each method is included, at five seeds, on ten realizations of each graph. \tabterm{Cells} counts '
            r'the graph-setting combinations in each range, \tabterm{Mean} is their mean detected overlap, and each difference '
            r'is '
            r'the mean over those combinations, positive where the Adjusted Rand index agreed less than \(\Omega\).'
        ),
        label='tab:collapse-rules',
    )


# mixing ranges of `tab:coarseness`
COARSENESS_STRATA = {
    'detectable': rf'\mu \le {sources.DETECTABLE_MU}',
    'beyond': rf'\mu > {sources.DETECTABLE_MU}',
}

# planted families
COARSENESS_FAMILIES = {suite: SUITE_NAMES[suite] for suite in ('lfr-om2', 'lfr-om3', 'sbm')}

# realdata families
REALDATA_FAMILIES = {suite: SUITE_NAMES[suite] for suite in ('lfr-om2', 'lfr-om3', 'sbm')}


@criteria_tables.register('tab:realdata-planted')
def realdata_planted() -> str:
    """Tabulate the real graphs' configurations on the planted suites."""
    cells = sources.realdata_configs()
    methods = list(sources.REALDATA_SETTINGS)
    columns = 11
    body: list[list[str]] = []
    for suite in dict.fromkeys(cell.suite for cell in cells):
        block = [
            [
                _math(
                    f'\\le {sources.DETECTABLE_MU}' if cell.stratum == 'detectable' else f'> {sources.DETECTABLE_MU}',
                ),
                str(cell.graphs),
                *(_pct(cell.debris[m]) for m in methods),
                *(f'{cell.stability[m]:.3f}' for m in methods),
                *(_accuracy(cell.accuracy[m]) for m in methods),
                f'{cell.stable_right}/{cell.compared}',
                _num(f'{cell.rho_debris_stability:+.2f}'),
            ]
            for cell in cells
            if cell.suite == suite
        ]
        body += [*([_rule(columns)] if body else []), *_grouped_rows(REALDATA_FAMILIES[suite], block)]
    [seeds] = {c.seeds for c in cells}
    graphs = {c.suite: c.graphs for c in cells if c.stratum == 'detectable'}
    realisations = graphs['lfr-om2'] // graphs['lfr-om3']
    oslom, slpa = (sources.REALDATA_SETTINGS[m] for m in methods)
    return table(
        wide=True,
        setup=r'\setlength{\tabcolsep}{3.5pt}',
        spec='lc' + 'c' * (columns - 2),
        environment='tabular',
        header_rows=[
            [
                '',
                '',
                '',
                r'\multicolumn{2}{c}{' + header('Very small') + '}',
                r'\multicolumn{2}{c}{' + header('Stability') + '}',
                r'\multicolumn{2}{c}{' + header('Accuracy') + '}',
                '',
                '',
            ],
            [
                header('Suite'),
                header(_math('\\mu')),
                header('Graphs'),
                *(header(m) for m in methods * 3),
                header('Concordant'),
                header(_math('\\rho')),
            ],
        ],
        prologue=[r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}'],
        body_rows=body,
        caption=(
            r'The two configurations used on the real graphs (Table~\ref{tab:cover-shape}), run on the planted suites '
            f'at the same settings: OSLOM at search depth 3/3 with threshold {oslom["threshold"]:g} and coverage '
            f'{oslom["coverage"]:g}, and SLPA without size shaping at \\(r = {slpa["threshold"]:g}\\), each at '
            f'{_spell(seeds)} seeds. The suites are named as in Table~\\ref{{tab:corpora}}, and the one with two '
            f'memberships is read in {_spell(realisations)} realizations, the other two in one. '
            r'\tabterm{Very small} communities have five or fewer members, \tabterm{Stability} is \(\Omega\) between '
            r'seeds, and \tabterm{Accuracy} is \(\Omega\) against the planted cover, each a mean over graphs. '
            r'\tabterm{Concordant} counts the graphs on which the more stable configuration was the more accurate, amongst '
            r'those on which the two differed in both, and \(\rho\) is the rank correlation between the share of very '
            r"small communities and stability over both configurations' graphs together."
        ),
        label='tab:realdata-planted',
    )


def _signed_rho(summary: tuple[float, int]) -> str:
    """Format a median coefficient with the number of graphs on which it is negative."""
    value, negative = summary
    return f'{_num(f"{value:+.2f}")} ({negative})'


@criteria_tables.register('tab:coarseness')
def coarseness() -> str:
    """Tabulate stability, Q_ov, and accuracy against the resolution of a graph by a cover."""
    columns = 8
    rows: list[list[str]] = []
    for suite in sources.STABILITY_SUITES:
        family: list[list[str]] = []
        for method in ('OSLOM', 'SLPA'):
            block = [
                [
                    _math(label),
                    str(summary.graphs),
                    _signed_rho(summary.stability),
                    _signed_rho(summary.q_ov),
                    _signed_rho(summary.accuracy),
                    f'{summary.ratio_to_truth:.2f}',
                ]
                for stratum, label in COARSENESS_STRATA.items()
                if (summary := sources.coarseness_summary(method, suite, stratum)) is not None
            ]
            if block:
                family += _grouped_rows(method, block)
        if family:
            rows += [*([_rule(columns)] if rows else []), *_grouped_rows(COARSENESS_FAMILIES[suite], family)]
    return table(
        wide=True,
        spec='ll' + 'c' * (columns - 2),
        environment='tabular',
        header_rows=[
            [
                header('Suite'),
                header('Method'),
                header(_math('\\mu')),
                header('Graphs'),
                header('Stability'),
                header(_math('Q_{ov}')),
                header('Accuracy'),
                header('Over planted'),
            ],
        ],
        body_rows=rows,
        caption=(
            r"Whether a criterion preferred the less resolved of a method's settings, over ten realizations of each "
            r"planted suite. Each cell is the median over graphs of the rank correlation, across a method's settings on "
            r'one graph, between the effective community count of Equation~\eqref{eq:effective-count} and stability, '
            r'\(Q_{ov}\), or accuracy (\(\Omega\) against the planted cover), with the number of graphs on which it was '
            r'negative in parentheses. A negative coefficient means that the criterion preferred the less '
            r"resolved setting. \tabterm{Over planted} is the median over graphs of the settings' mean effective "
            r"community count divided by the planted cover's. \tabterm{Graphs} are counted where the settings can be "
            r'ranked, and '
            r'\(\mu\) is the requested value. The suites are named as in Table~\ref{tab:corpora}.'
        ),
        label='tab:coarseness',
    )
