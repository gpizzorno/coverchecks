"""Module implementing shared functionality for paper floats: table placement and formatting, shared tables, and helpers."""

from __future__ import annotations

import functools
import io
import re
import struct
import warnings
import zlib
from typing import TYPE_CHECKING, Any, cast

from research_helpers.build import Kind, Registry
from research_helpers.figures import render
from research_helpers.latex import header, table

from coverchecks.report import sources

if TYPE_CHECKING:
    from collections.abc import Callable


# the classes of tables in the single-column layout
FULL, WRAP = 'full', 'wrap'


# float's placement specifiers
TBP, BOTTOM, TOP = 'tbp', 'b!', 't'


# the sides for wrapped tables
RIGHT, LEFT = 'R', 'L'


# the allowed positions for each class of table
POSITIONS = {FULL: (TBP, TOP, BOTTOM), WRAP: (RIGHT, LEFT)}


# a column environment set to a given width, with its column specification
_SIZED = re.compile(r'\\begin\{(tabulary|tabularx)\}\{[^{}]*\}\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}')

_NATURAL_COLUMN = {'L': 'l', 'J': 'l', 'X': 'l', 'C': 'c', 'R': 'r'}


def _outside_braces(spec: str) -> str:
    """Return the column types of a specification, with its brace groups removed at any depth."""
    while (stripped := re.sub(r'\{[^{}]*\}', '', spec)) != spec:
        spec = stripped
    return spec


def _natural_width(body: str) -> str:
    """Rewrite a ``tabulary`` or ``tabularx`` as a ``tabular`` at its natural width, with its wrapping columns plain."""

    def plain(match: re.Match[str]) -> str:
        spec, depth = [], 0
        for char in match.group(2):
            depth += (char == '{') - (char == '}')
            spec.append(_NATURAL_COLUMN.get(char, char) if depth == 0 else char)
        return '\\begin{tabular}{' + ''.join(spec) + '}'

    body = _SIZED.sub(plain, body)
    return re.sub(r'\\end\{(tabulary|tabularx)\}', r'\\end{tabular}', body)


def place(float_text: str, placement: tuple[str, str]) -> str:
    r"""Re-set one emitted table float for its class and position in its paper's layout (:data:`CRITERIA_PLACEMENT`).

    Arguments:
        float_text: a ``table`` or ``table*`` as :func:`research_helpers.latex.table` writes it.
        placement: a class and one of its positions (:data:`POSITIONS`), such as ``(FULL, TBP)``.

    Returns:
        The table and caption in a ``table`` at ``\textwidth``, or in a ``wraptable`` on the position's side.

    """
    kind, position = placement
    if position not in POSITIONS.get(kind, ()):
        msg = f'unknown placement {placement!r}'
        raise ValueError(msg)
    opening, *body, closing = float_text.rstrip('\n').split('\n')
    if not (opening.startswith('\\begin{table') and closing.startswith('\\end{table')):
        msg = f'not a table float: {opening!r}'
        raise ValueError(msg)
    body = [line for line in body if line.strip() != '\\centering']
    start = next(i for i, line in enumerate(body) if '\\begin{tabu' in line)
    # a % after each setup line
    text = '\n'.join([*(line + '%' for line in body[:start]), *body[start:]])
    if kind == FULL:
        sized = _SIZED.search(text)
        if sized and sized.group(1) == 'tabulary' and not re.search(r'[LCRJ]', _outside_braces(sized[2])):
            # no column wraps
            text = _natural_width(text)
        if text.count('\\begin{tabular}{') > 1:
            msg = 'a nested tabular cannot be told from the table'
            raise ValueError(msg)
        text = text.replace('\\begin{tabular}{', '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}')
        text = text.replace('\\end{tabular}', '\\end{tabular*}')
        return f'\\begin{{table}}[{position}]\n{text}\n\\end{{table}}\n'
    return f'\\begin{{wraptable}}{{{position}}}{{0pt}}\n{_natural_width(text)}\n\\end{{wraptable}}\n'


class PlacedRegistry(Registry):
    """A registry that re-sets its floats for a document's layout, leaving the emitters unchanged."""

    def __init__(self, kind: Kind, placement: dict[str, tuple[str, str]]) -> None:
        """Create an empty registry that places its floats by ``placement``, a map from label to class and position."""
        super().__init__(kind)
        self.placement = placement

    def register(self, label: str, *, description: str = '', **metadata: Any) -> Callable[[Any], Any]:
        """Register an emitter behind :func:`place`, and return the decorated function unchanged."""
        store = super().register(label, description=description, **metadata)

        def decorator(emitter: Callable[[], str]) -> Callable[[], str]:
            @functools.wraps(emitter)
            def placed() -> str:
                return place(emitter(), self.placement[label])

            store(placed)
            return emitter

        return decorator


# the words used for yes and no in the table cells
YES, NO = 'yes', 'no'


def _thousands(value: int) -> str:
    """Format an integer for a table cell, with commas as thousands separators."""
    return f'{value:,}'


# a real minus sign
MINUS = '\u2212'


def _math(tex: str) -> str:
    r"""Wrap maths for a cell or a header in ``\(...\)``, which ``table`` sets as text in the table's typeface."""
    return f'\\({tex}\\)'


def _num(text: str) -> str:
    """Set an already formatted number as text, with a real minus sign."""
    return text.replace('-', MINUS)


def _pct(value: float, places: int = 1) -> str:
    """Set a percentage with the sign on the value rather than in the heading."""
    return f'{value:.{places}f}\\%'


def _rule(columns: int) -> list[str]:
    """Return a thin rule across the table between two groups of rows, as a one-cell body row."""
    return [f'\\cmidrule(lr){{1-{columns}}}']


def _grouped_rows(label: str, rows: list[list[str]]) -> list[list[str]]:
    """Put `label` in the first column of a block of rows, spanning the block and vertically centred on it."""
    first, *rest = rows
    span = f'\\multirow{{{len(rows)}}}{{*}}{{{label}}}' if rest else label
    return [[span, *first], *[['', *row] for row in rest]]


# the order in which methods appear in tables
METHOD_ORDER = (
    'OSLOM',
    'SLPA',
    'ego-splitting',
    'CD-DAWN',
    'CPMd',
    'link communities',
    'CoDA',
    'Leiden',
    'Infomap',
    'DC-SBM',
)


def _method_rank(method: str) -> int:
    """Return a method's position in :data:`METHOD_ORDER`, ignoring a qualifier in brackets."""
    return METHOD_ORDER.index(method.split(' (', maxsplit=1)[0])


# the real datasets, set through `\corpus` wherever a cell names one
CORPUS_NAMES = ('Advogato', 'Enron', 'wiki-topcats', 'email-Eu-core', 'DBLP')


# the sections of each document that use each dataset
CORPUS_ROLES: dict[str, dict[str, tuple[str, ...]]] = {
    'criteria': {
        'LFR planted-overlap': ('sec:peak', 'sec:stability', 'sec:comparison'),
        'LFR planted-overlap, 10,000 nodes': ('sec:peak',),
        'LFR planted-overlap, 50,000 nodes': ('sec:peak', 'sec:matched'),
        'LFR planted-overlap, three memberships': (
            'sec:stability',
            'sec:generalisation',
            'sec:discussion-index',
        ),
        'LFR planted-overlap, four memberships': ('sec:generalisation',),
        'LFR planted-overlap, five memberships': ('sec:generalisation',),
        'LFR weighted planted-overlap': ('sec:inversion', 'sec:weights', 'sec:battery'),
        'LFR weighted, varied contrast': ('sec:weights',),
        'LFR weighted, weights only': ('sec:weights',),
        'LFR weighted, real weight samples': ('sec:inversion', 'sec:weights', 'sec:battery'),
        'SBM planted-overlap': ('sec:stability', 'sec:generalisation'),
        'DBLP co-authorship': ('sec:peak',),
        'wiki-topcats, first five': ('sec:matched',),
        'Advogato': ('sec:stability', 'sec:weights'),
        'Enron (internal)': ('sec:stability', 'sec:weights', 'sec:battery'),
        'Enron (unrestricted)': ('sec:stability', 'sec:battery'),
    },
    'comparison': {
        'LFR planted-overlap': ('sec:comparison',),
        'LFR planted-overlap, 10,000 nodes': ('sec:comparison-scale',),
        'LFR planted-overlap, 50,000 nodes': ('sec:comparison-scale',),
        # the comparison paper's label is `sec:limits-comp`, the criteria paper's `sec:limits-corpora`
        'LFR planted-overlap, three memberships': (
            'sec:where',
            'sec:generalisation',
            'sec:recovery',
            'sec:limits-comp',
        ),
        'LFR planted-overlap, four memberships': ('sec:where', 'sec:generalisation', 'sec:recovery'),
        'LFR planted-overlap, five memberships': ('sec:where', 'sec:generalisation', 'sec:recovery'),
        'LFR planted-overlap, sparse': ('sec:comparison', 'sec:discussion-reversal'),
        'LFR weighted planted-overlap': ('sec:configuration',),
        'LFR weighted, varied contrast': ('sec:configuration',),
        'LFR weighted, weights only': ('sec:configuration',),
        'LFR weighted, real weight samples': ('sec:configuration',),
        'SBM planted-overlap': ('sec:generalisation', 'sec:recovery', 'sec:competence'),
        'wiki-topcats': ('sec:transfer',),
        'email-Eu-core': ('sec:transfer',),
        'Advogato': ('sec:configuration',),
        'Enron (internal)': ('sec:fragmentation', 'sec:configuration'),
        'Enron (unrestricted)': ('sec:fragmentation',),
    },
}


def corpus_cell(name: str) -> str:
    r"""Set a dataset name as a table cell."""
    for corpus in CORPUS_NAMES:
        if name.startswith(corpus):
            return f'\\corpus{{{corpus}}}{name[len(corpus) :]}'
    return name


# each planted suite's printed name, without the word "suite", and its membership cap
# the keys are the names in `runs/corpora.json`
PLANTED_SUITES = {
    'SBM planted-overlap': ('Block-model', 2),
    'LFR planted-overlap': ('Main', 2),
    'LFR planted-overlap, 10,000 nodes': ('10,000-node', 2),
    'LFR planted-overlap, 50,000 nodes': ('50,000-node', 2),
    'LFR planted-overlap, three memberships': ('Three-membership', 3),
    'LFR planted-overlap, four memberships': ('Four-membership', 4),
    'LFR planted-overlap, five memberships': ('Five-membership', 5),
    'LFR planted-overlap, sparse': ('Sparse', 2),
    'LFR weighted planted-overlap': ('Weighted', 2),
    'LFR weighted, varied contrast': ('Contrast', 2),
    'LFR weighted, weights only': ('Weights-only', 2),
    'LFR weighted, real weight samples': ('Real-weight', 2),
}


# the names used in the `tab:corpora` table for datasets that do not have their own row
CORPUS_TABLE_NAMES = {
    'wiki-topcats, first five': 'wiki-topcats',
    **{name: f'{label} suite' for name, (label, _) in PLANTED_SUITES.items()},
}


# the names of the planted suites as they appear in the "Suite" column of the table
SUITE_NAMES = {
    'lfr-om2': PLANTED_SUITES['LFR planted-overlap'][0],
    'lfr-om3': PLANTED_SUITES['LFR planted-overlap, three memberships'][0],
    'lfr-om4': PLANTED_SUITES['LFR planted-overlap, four memberships'][0],
    'lfr-om5': PLANTED_SUITES['LFR planted-overlap, five memberships'][0],
    'sbm': PLANTED_SUITES['SBM planted-overlap'][0],
    'lfr-sparse': PLANTED_SUITES['LFR planted-overlap, sparse'][0],
}


# `tab:corpora` as each document sets it
CORPORA_LAYOUT = {
    'criteria': (
        r'>{\raggedright\arraybackslash}Xcrrrccll',
        'Reference cover',
        {'none (titles are ranks)': 'none', 'publication venues': 'venues', 'editorial categories': 'categories'},
    ),
    'comparison': (
        r'@{}lccccccl>{\raggedright\arraybackslash}X@{}',
        'Reference',
        {
            'none (titles are ranks)': 'none',
            'editorial categories': 'categories',
            'departments (partition)': 'departments',
            'planted cover': 'planted',
        },
    ),
}


# the row order of `tab:corpora`
CORPUS_ORDER = (
    'DBLP co-authorship',
    'wiki-topcats',
    'wiki-topcats, first five',
    'email-Eu-core',
    'Advogato',
    'Enron (internal)',
    'Enron (unrestricted)',
    'SBM planted-overlap',
    'LFR planted-overlap',
    'LFR planted-overlap, 10,000 nodes',
    'LFR planted-overlap, 50,000 nodes',
    'LFR planted-overlap, three memberships',
    'LFR planted-overlap, four memberships',
    'LFR planted-overlap, five memberships',
    'LFR planted-overlap, sparse',
    'LFR weighted planted-overlap',
    'LFR weighted, varied contrast',
    'LFR weighted, weights only',
    'LFR weighted, real weight samples',
)


def _corpora(document: str) -> str:
    """Describe the datasets a document uses, their structure, and where each is used."""
    roles = CORPUS_ROLES[document]
    unordered = {c.name for c in sources.corpora() if c.name in roles} - set(CORPUS_ORDER)
    if unordered:
        msg = f'no place in CORPUS_ORDER for {", ".join(sorted(unordered))}'
        raise ValueError(msg)
    spec, reference_heading, reference_labels = CORPORA_LAYOUT[document]
    rows = []
    for corpus in sorted((c for c in sources.corpora() if c.name in roles), key=lambda c: CORPUS_ORDER.index(c.name)):
        suite = PLANTED_SUITES.get(corpus.name)
        # a planted suite's count is one realization's, times the number of realizations
        times = f' × {corpus.realisations}' if corpus.realisations > 1 else ''  # noqa: RUF001
        rows.append(
            [
                corpus_cell(CORPUS_TABLE_NAMES.get(corpus.name, sources.printed_name(corpus.name))),
                str(suite[1]) if suite else '',
                f'{corpus.graphs}{times}',
                _thousands(corpus.nodes),
                _thousands(corpus.edges),
                YES if corpus.directed else NO,
                YES if corpus.weighted else NO,
                reference_labels.get(corpus.truth, corpus.truth),
                ', '.join(rf'\S\ref{{{label}}}' for label in roles[corpus.name]),
            ],
        )
    missing = set(roles) - {corpus.name for corpus in sources.corpora()}
    if missing:
        msg = f'no corpus named {", ".join(sorted(missing))} in sources.corpora()'
        raise ValueError(msg)

    return table(
        wide=True,
        spec=spec,
        header_rows=[
            [
                header('Dataset'),
                header('Memb.'),
                header('Graphs'),
                header('Nodes'),
                header('Edges'),
                header('Dir.'),
                header('Wgt.'),
                header(reference_heading),
                header('Use'),
            ],
        ],
        body_rows=rows,
        caption=(
            'Datasets used in this paper. The planted suites were generated by LFR, except the block-model suite, and '
            r'\tabterm{Memb.} is the number of memberships of each overlapping node. \tabterm{Graphs} is the number of '
            'graphs, which for a planted suite is the number in one realization times the number of realizations, each a '
            'fresh draw from the same parameters. Node and edge counts are medians for datasets with more than one '
            r'graph. \tabterm{Dir.} and \tabterm{Wgt.} mark directed and weighted graphs, '
            + (
                r'a reference cover marked \tabterm{part.} is a partition, '
                if any('(part.)' in row[7] for row in rows)
                else ''
            )
            + r'and \tabterm{Use} gives the sections in which each dataset is mainly used.'
        ),
        label='tab:corpora',
        environment='tabularx',
    )


# spell out small integers as words for table captions
_NUMBER_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten')


def _spell(value: int) -> str:
    """Return a small integer as a word, or as digits when it is too large to spell."""
    return _NUMBER_WORDS[value] if value < len(_NUMBER_WORDS) else f'{value:,}'


# the labels for each weight configuration in both papers, corresponding to OSLOM's flags
ARM_LABELS = {'unweighted': '\\texttt{-uw}', 'weighted': '\\texttt{-w}'}


# only these pairs are allowed to have sampled stability estimates
SAMPLED_STABILITY = {('Enron (internal)', 'CD-DAWN'), ('Enron (full)', 'CD-DAWN')}


def _omega_cell(shape: sources.CoverShape) -> str:
    """Format one stability cell, with a dagger on a sampled estimate."""
    if shape.omega is None:
        return 'not computed'
    if shape.omega_sampled:
        if (shape.corpus, shape.method) not in SAMPLED_STABILITY:
            msg = f'{shape.corpus} {shape.method} {shape.arm}: a sampled Omega outside the four admitted arms'
            raise ValueError(msg)
        return f'{shape.omega:.3f}\\textsuperscript{{\\dag}}'
    return f'{shape.omega:.3f}'


def _block_label(corpus: str) -> str:
    r"""Return the label of a block of rows, with a qualified name set on two lines."""
    name, comma, qualifier = sources.printed_name(corpus).partition(', ')
    cell = corpus_cell(name)
    return f'\\shortstack[l]{{{cell},\\\\{qualifier}}}' if comma else cell


# the reporting rule for the daggered stability estimates in the tables
_REPORTING_RULE = {
    'criteria': r'(Section~\ref{sec:reporting})',
    'comparison': r'\ponep[30--31]{sec:reporting}{Section~5.4}',
}


def _cover_shape(document: str) -> str:
    """Describe what each method configuration returns on the two real correspondence networks."""
    shapes = sources.cover_shapes()
    with_q_ov = document == 'criteria'
    columns = 13 if with_q_ov else 12
    rows: list[list[str]] = []
    for corpus in dict.fromkeys(shape.corpus for shape in shapes):
        block = [
            [
                shape.method,
                ARM_LABELS[shape.arm],
                f'{shape.k:,.0f}',
                f'{shape.k_above_floor:,.0f}',
                _pct(shape.debris_pct),
                f'{shape.median_size:.0f}',
                _pct(100 * shape.largest_share),
                _pct(shape.overlap_pct, 2),
                # stability's node universe
                _pct(cast('float', shape.coverage_pct)),
                _omega_cell(shape),
                '---' if shape.omega_interval is None else '{:.3f}--{:.3f}'.format(*shape.omega_interval),
                *([f'{shape.q_ov:.3f}'] if with_q_ov else []),
            ]
            # in :data:`METHOD_ORDER`, not the result files' order
            for shape in sorted((s for s in shapes if s.corpus == corpus), key=lambda s: _method_rank(s.method))
        ]
        rows += [*([_rule(columns)] if rows else []), *_grouped_rows(_block_label(corpus), block)]
    [seeds] = {shape.n_seeds for shape in shapes}
    assert seeds is not None
    return table(
        wide=True,
        # padding below the default 6pt, so that 13 columns fit the text width
        setup=r'\setlength{\tabcolsep}{2.2pt}',
        # plain `tabular`, since a wrapping dataset column would hyphenate "Enron (internal)"
        spec='lll' + 'c' * (columns - 3),
        header_rows=[
            [
                header('Dataset'),
                header('Method'),
                header('Weights'),
                header(_math('k')),
                header(_math(f'k_{{\\ge {sources.SIZE_FLOOR}}}')),
                header('Very small'),
                header('Med.'),
                header('Largest'),
                header('Overlap'),
                header('Placed'),
                header(_math('\\Omega')),
                header('Interval'),
                *([header(_math('Q_{ov}'))] if with_q_ov else []),
            ],
        ],
        body_rows=rows,
        caption=(
            r'Cover shape on the two networks without a reference cover, with \corpus{Enron} as both the internal and '
            r'the unrestricted graph. '
            f'\\(k\\) is the number of communities and \\(k_{{\\ge {sources.SIZE_FLOOR}}}\\) the number with '
            f'{sources.SIZE_FLOOR} or more members. \\tabterm{{Very small}} is the share of communities with '
            f'{_spell(sources.DEBRIS_SIZE)} or fewer members, \\tabterm{{Med.}} is the median community size, '
            r"\tabterm{Largest} is the share of the graph's nodes in the largest community, \tabterm{Overlap} is the "
            r"share of placed nodes in more than one community, and \tabterm{Placed} is the share of the graph's nodes "
            r"in at least one community, each a mean over the seeds' covers. "
            r'\(\Omega\) is stability, the mean agreement over every pair of the '
            f'{_spell(seeds)} seeds on the nodes that at least one of their covers places, with a 95 percent interval '
            r'from a bootstrap over seeds. '
            + (r"\(Q_{ov}\) is the overlapping modularity, averaged over the seeds' covers. " if with_q_ov else '')
            + r'A dagger (\textsuperscript{\dag}) marks a sampled '
            f'estimate of \\(\\Omega\\) {_REPORTING_RULE[document]}.'
        ),
        label='tab:cover-shape',
    )


# the human-readable labels for each hub-handling rule in the tables
HUB_LABELS = {
    'full graph (baseline)': 'hub left in place (baseline)',
    'hub removed': 'hub removed before detection',
    're-attached: adjacency >=25% (retired)': 're-attached where adjacency \\(\\ge\\)~25\\%',
    're-attached: residual, degree null': 're-attached on a degree-corrected null',
    're-attached: residual, ER null': r're-attached on an Erd\H{o}s--R\'enyi null',
    'top-5 hubs removed': 'five highest-degree nodes removed',
}


def _resolved_cell(difference: float, direction: int, places: int) -> str:
    """Format a signed paired difference, in bold where its interval excludes zero."""
    text = f'{difference:+.{places}f}'
    text = f'{0:.{places}f}' if float(text) == 0 else _num(text)
    return f'\\textbf{{{text}}}' if direction else text


# the human-readable labels for each weighted arm configuration in the tables
WEIGHT_ARM_FLAGS = {'dropped': ARM_LABELS['unweighted'], 'used': ARM_LABELS['weighted']}


def _weight_arms(methods: tuple[str, ...] = ()) -> str:
    """Tabulate the weighted suite's configurations for OSLOM, the baseline, and any further methods."""
    rows = sources.weighted_suite(methods)
    design = sources.weighted_suite_design()
    # each configuration label split into its method and its weights
    split = [(row.arm.split(', weights '), row) for row in rows]
    body: list[list[str]] = []
    for method in sorted(dict.fromkeys(method for (method, _), _ in split), key=METHOD_ORDER.index):
        block = [
            [WEIGHT_ARM_FLAGS[weights], f'{row.whole:.4f}', f'{row.subset:.4f}']
            for (m, weights), row in split
            if m == method
        ]
        body += [*([_rule(4)] if body else []), *_grouped_rows(method, block)]
    best = rows[0]
    designs = best.graphs // design[0]
    return table(
        spec='llcc',
        environment='tabular',
        header_rows=[
            ['', '', r'\multicolumn{2}{c}{' + header('Mean \\(\\Omega\\)') + '}'],
            [
                header('Method'),
                header('Weights'),
                header(f'All {best.graphs}'),
                header('Overlapping'),
            ],
        ],
        prologue=[r'\cmidrule(lr){3-4}'],
        body_rows=body,
        caption=(
            (
                r'Mean \(\Omega\) accuracy under the matched protocol for OSLOM and the partition baseline on the weighted '
                r'planted suite, each with and without the edge weights. '
                if not methods
                else r'Mean \(\Omega\) accuracy under the matched protocol on the weighted planted suite for the '
                f'{_spell(2 + len(methods))} methods run with and without the edge weights, each over its own grid. '
            )
            # the tail differs between the two papers
            + (
                r'\tabterm{All '
                f'{best.graphs}}} covers every graph realization, and \\tabterm{{Overlapping}} the '
                f'{_spell(best.subset_graphs)} with '
                r'planted overlap at \(\mu \le '
                f'{sources.DETECTABLE_MU}'
                r'\). The suite has '
                f'{_spell(designs)} parameter sets, each in {_spell(design[0])} realizations at {_spell(design[1])} '
                r'seeds, and both configurations of a method use the same graphs, grid, and seeds.'
                if not methods
                else r'The two data columns give the mean over all '
                f'{best.graphs} graph realizations and over the {_spell(best.subset_graphs)} with planted overlap at '
                r'\(\mu \le '
                f'{sources.DETECTABLE_MU}'
                r'\). The suite has '
                f'{_spell(designs)} parameter sets in {_spell(design[0])} realizations each, every run at '
                f'{_spell(design[1])} seeds, and the two configurations of a method share graphs, grid, and seeds.'
            )
        ),
        label='tab:weight-arms',
    )


def _accuracy(value: float) -> str:
    """Format an accuracy to three places, without the minus sign of a negative that rounds to zero."""
    text = f'{value:.3f}'
    return text[1:] if text == '-0.000' else text


def _png(figure, rect: tuple[float, float, float, float] | None = None) -> bytes:
    """Render a figure to PNG bytes, uncropped, at exactly the width the print profile sized it for."""
    figure.tight_layout(pad=0.4, rect=rect)
    return _encode_png(render(figure, tight=False))


def _subplots(*args: Any, figsize: tuple[float, float] | None = None, **kwargs: Any) -> tuple[Any, Any]:
    """Return a figure and its axes.

    A GUI backend resizes a figure to whole screen pixels when pyplot opens a canvas for it, so a figure made through
    pyplot depends on the session that drew it. This one renders through Agg in every session.
    """
    from matplotlib.figure import Figure  # noqa: PLC0415

    figure = Figure(figsize=figsize)
    return figure, figure.subplots(*args, **kwargs)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def _encode_png(rendered: bytes) -> bytes:
    """Re-encode a rendered PNG so that its bytes depend only on its pixels and its resolution.

    Pillow compresses with the zlib its wheel bundles, which is zlib-ng on some platforms and zlib on others, and the
    two write different bytes for the same pixels. This writes unfiltered eight-bit RGBA rows, compressed by the
    standard library's zlib at level 9, in four chunks: the header, the resolution, the data, and the end.
    """
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    if 'ng' in zlib.ZLIB_RUNTIME_VERSION:
        warnings.warn(
            f'zlib {zlib.ZLIB_RUNTIME_VERSION} compresses differently from zlib, so the figures written here '
            'match the committed ones in pixels but not in bytes',
            stacklevel=2,
        )
    image = Image.open(io.BytesIO(rendered))
    per_metre = round(image.info['dpi'][0] / 0.0254)
    pixels = np.asarray(image.convert('RGBA'))
    height, width, _ = pixels.shape
    rows = np.hstack([np.zeros((height, 1), np.uint8), pixels.reshape(height, width * 4)])
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0))
        + _png_chunk(b'pHYs', struct.pack('>IIB', per_metre, per_metre, 1))
        + _png_chunk(b'IDAT', zlib.compress(rows.tobytes(), 9))
        + _png_chunk(b'IEND', b'')
    )


# the detectable mixing parameter for the planted suite
DETECTABLE_MU = sources.DETECTABLE_MU


# each method's colour, the same in every figure of both papers
METHOD_COLOURS: dict[str, str] = {
    'OSLOM': '#0173B2',
    'SLPA': '#DE8F05',
    'ego-splitting': '#D62728',
    'CD-DAWN': '#56B4E9',
    'CPMd': '#EB6834',
    'link communities': '#6250D6',
    'CoDA': '#E87BA4',
    sources.BASELINE: '#333333',
}
