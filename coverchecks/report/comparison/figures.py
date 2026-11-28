"""Module generating the comparison paper's figures."""

from __future__ import annotations

from research_helpers.build import FIGURES, Registry
from research_helpers.figures import apply_style

from coverchecks.report import sources
from coverchecks.report.common import DETECTABLE_MU, METHOD_COLOURS, _png

comparison_figures = Registry(FIGURES)

METHOD_MARKERS = {
    'OSLOM': 'o',
    'SLPA': 's',
    'ego-splitting': '^',
    'CD-DAWN': 'v',
    'CPMd': 'D',
    'link communities': 'X',
    'CoDA': 'P',
    sources.BASELINE: None,
}


def _mixing_ticks(ax) -> None:
    """Label the mixing axis from 0.1 to 0.8 in steps of 0.1, with 0.75 as a bare minor tick."""
    ax.set_xticks([round(0.1 * i, 1) for i in range(1, 9)])
    ax.set_xticks([0.75], minor=True)


# first non-method series of a figure
NON_METHOD_DARK = '#006C2C'

# second series
NON_METHOD_LIGHT = '#40AA5D'

# ramp of colours for an ordered quantity
NON_METHOD_RAMP = ('#40AA5D', '#228A44', '#006C2C', '#00441B')

# reference line's colour
REFERENCE_INK = '#999999'


def _method_colors() -> dict[str, str]:
    """Return each method's colour (`METHOD_COLOURS`)."""
    return dict(METHOD_COLOURS)


def _mean_by(pairs: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    """Return the first elements and the mean of the second elements for each distinct first element."""
    grouped: dict[float, list[float]] = {}
    for key, value in pairs:
        grouped.setdefault(key, []).append(value)
    keys = sorted(grouped)
    return keys, [sum(grouped[k]) / len(grouped[k]) for k in keys]


def _realisation_range(triples: list[tuple[float, float, str]]) -> tuple[list[float], list[float]]:
    """Return the lowest and highest realization mean at each first element, ascending.

    Arguments:
        triples: (x, value, stem) tuples, where the stem names the realization.

    """
    grouped: dict[float, dict[int, list[float]]] = {}
    for key, value, stem in triples:
        grouped.setdefault(key, {}).setdefault(sources.realisation_of(stem), []).append(value)
    keys = sorted(grouped)
    means = [[sum(v) / len(v) for v in grouped[k].values()] for k in keys]
    return [min(m) for m in means], [max(m) for m in means]


@comparison_figures.register('fig:methods-vs-mu')
def methods_vs_mu() -> bytes:
    """Plot accuracy against the planted cover as the graphs get harder."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    scores = sources.method_scores(methods=sources.COMPARISON_METHODS)
    apply_style(width='column')
    figure, ax = plt.subplots()

    # the baseline is drawn first
    order = [sources.BASELINE, *(m for m in METHOD_MARKERS if m != sources.BASELINE)]
    for method in order:
        points = [(s.mu, s.gt_omega) for s in scores if s.method == method]
        if not points:
            continue
        mus, means = _mean_by(points)
        if sources.MIXING != 'requested':
            # each point is drawn at its graphs' mean declared mixing
            _, mus = _mean_by([(s.mu, s.mixing) for s in scores if s.method == method])
        is_baseline = method == sources.BASELINE
        [line] = ax.plot(
            mus,
            means,
            label=sources.printed_method(method),
            marker=METHOD_MARKERS[method],
            markersize=4,
            linewidth=1.8 if is_baseline else 1.1,
            linestyle='--' if is_baseline else '-',
            color=METHOD_COLOURS[method],
            zorder=1 if is_baseline else 2,
        )
        # the range of the realizations' means at each mu
        low, high = _realisation_range([(s.mu, s.gt_omega, s.stem) for s in scores if s.method == method])
        ax.fill_between(mus, low, high, color=line.get_color(), alpha=0.18, linewidth=0, zorder=0)

    ax.set_xlabel(r'Mixing parameter $\mu$' + ('' if sources.MIXING == 'requested' else f' ({sources.MIXING})'))
    ax.set_ylabel(r'Accuracy against the planted cover, $\Omega$')
    ax.set_ylim(0, 1)
    _mixing_ticks(ax)
    ax.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2, loc='lower left')
    return _png(figure)


@comparison_figures.register('fig:overlap-margin')
def overlap_margin() -> bytes:
    """Plot OSLOM's margin over the baseline against planted overlap, in the two mixing regimes."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    scores = sources.method_scores()
    margins = sources.margin_over_baseline(scores, 'OSLOM')
    apply_style(width='column')
    figure, ax = plt.subplots()

    regimes = (
        (rf'$\mu \leq {DETECTABLE_MU}$', lambda s: s.mixing <= DETECTABLE_MU, 'o', '-', NON_METHOD_DARK),
        (rf'$\mu > {DETECTABLE_MU}$', lambda s: s.mixing > DETECTABLE_MU, 'v', '--', NON_METHOD_LIGHT),
    )
    for label, keep, marker, style, colour in regimes:
        overlaps, means = _mean_by([(s.planted_overlap, s.gt_omega) for s in margins if keep(s)])
        [line] = ax.plot(
            overlaps,
            means,
            label=label,
            marker=marker,
            markersize=5,
            linewidth=1.3,
            linestyle=style,
            color=colour,
        )
        low, high = _realisation_range([(s.planted_overlap, s.gt_omega, s.stem) for s in margins if keep(s)])
        ax.fill_between(overlaps, low, high, color=line.get_color(), alpha=0.18, linewidth=0, zorder=0)

    # parity with the baseline
    ax.axhline(0.0, linewidth=0.8, color=REFERENCE_INK, zorder=0)
    ax.set_xlabel('Planted overlap (% of nodes)')
    ax.set_ylabel(r'$\Omega$ margin over ' + sources.BASELINE)
    ax.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2)
    return _png(figure)


@comparison_figures.register('fig:weight-arm-accuracy')
def weight_arm_accuracy() -> bytes:
    """Plot the cost in accuracy of passing weights to the method, paired graph by graph."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    deltas = sources.weight_arm_deltas()
    apply_style(width='column')
    figure, ax = plt.subplots()

    overlaps = sorted({d.planted_overlap for d in deltas})
    # every graph realization
    order = {stem: i for i, stem in enumerate(sorted(d.stem for d in deltas))}
    jitter = {d.stem: 0.8 * (order[d.stem] % 9 - 4) / 4 for d in deltas}
    ax.scatter(
        [d.planted_overlap + jitter[d.stem] for d in deltas],
        [d.gt_omega for d in deltas],
        s=12,
        alpha=0.4,
        color=NON_METHOD_LIGHT,
        edgecolors='none',
        label='One graph',
    )
    _, means = _mean_by([(d.planted_overlap, d.gt_omega) for d in deltas])
    [line] = ax.plot(overlaps, means, marker='o', markersize=5, linewidth=1.4, color=NON_METHOD_DARK, label='Mean')
    low, high = _realisation_range([(d.planted_overlap, d.gt_omega, d.stem) for d in deltas])
    ax.fill_between(overlaps, low, high, color=line.get_color(), alpha=0.18, linewidth=0, zorder=0)

    ax.axhline(0.0, linewidth=0.8, color=REFERENCE_INK, zorder=0)
    ax.set_xlabel('Planted overlap (% of nodes)')
    ax.set_ylabel(r'$\Omega$ gain from dropping weights')
    ax.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2)
    return _png(figure)


@comparison_figures.register('fig:weight-arm-overlap')
def weight_arm_overlap() -> bytes:
    """Plot how much overlap each configuration detects against how much was planted."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    arms = sources.weight_arms()
    apply_style(width='column')
    figure, ax = plt.subplots()

    styles = {
        'unweighted': ('o', '-', 'Method run unweighted', NON_METHOD_DARK),
        'weighted': ('v', '--', 'Method given the weights', NON_METHOD_LIGHT),
    }
    for arm, (marker, linestyle, label, colour) in styles.items():
        points = [(a.planted_overlap, a.overlap_pct) for a in arms if a.arm == arm]
        planted, detected = _mean_by(points)
        [line] = ax.plot(
            planted,
            detected,
            marker=marker,
            linestyle=linestyle,
            markersize=5,
            linewidth=1.3,
            color=colour,
            label=label,
        )
        low, high = _realisation_range([(a.planted_overlap, a.overlap_pct, a.stem) for a in arms if a.arm == arm])
        ax.fill_between(planted, low, high, color=line.get_color(), alpha=0.18, linewidth=0, zorder=0)

    limit = max(a.planted_overlap for a in arms)
    ax.plot([0, limit], [0, limit], linewidth=0.9, linestyle=':', color='0.35', zorder=0, label='Parity')

    ax.set_xlabel('Planted overlap (% of nodes)')
    ax.set_ylabel('Detected overlap (% of nodes)')
    ax.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2, loc='upper left')
    return _png(figure)


@comparison_figures.register('fig:recovery-by-cap')
def recovery_by_cap() -> bytes:
    """Plot OSLOM's margin and its assignments as the membership cap rises."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    cells = sources.multiplicity_margins()
    rows = {(r.suite, r.planted): r for r in sources.membership_recovery()}
    caps = sorted({cell.cap for cell in cells})
    apply_style(width='text')
    figure, (left, right) = plt.subplots(1, 2)
    # the non-method ramp
    shades = dict(zip(caps, NON_METHOD_RAMP, strict=True))
    markers = dict(zip(caps, ('o', 's', '^', 'D'), strict=True))
    for cap in caps:
        mine = sorted((cell.planted_overlap, cell.margin['omega']) for cell in cells if cell.cap == cap)
        left.plot(
            [x for x, _ in mine],
            [y for _, y in mine],
            marker=markers[cap],
            markersize=4,
            linewidth=1.2,
            color=shades[cap],
            label=f'{cap} memberships',
        )
    left.axhline(0.0, linewidth=0.8, color=REFERENCE_INK, zorder=0)
    left.set_xticks(sorted({cell.planted_overlap for cell in cells}))
    left.set_xlabel('Planted overlap (% of nodes)')
    left.set_ylabel(r'$\Omega$ margin over ' + sources.BASELINE)
    left.set_title('(a)', loc='left', fontsize='medium')
    left.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2)

    several = [rows[f'om{cap}', cap].held for cap in caps]
    single = [rows[f'om{cap}', 1].held for cap in caps]
    right.plot(
        caps,
        several,
        marker='o',
        markersize=4,
        linewidth=1.2,
        color=NON_METHOD_DARK,
        label='Nodes planted in that many',
    )
    right.plot(
        caps,
        single,
        marker='s',
        markersize=4,
        linewidth=1.2,
        linestyle='--',
        color=NON_METHOD_LIGHT,
        label='Nodes planted in one',
    )
    right.set_xticks(caps)
    right.set_ylim(0.95, 1.5)
    right.set_xlabel('Memberships per overlapping node')
    right.set_ylabel('Communities assigned per node')
    right.set_title('(b)', loc='left', fontsize='medium')
    right.legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2)
    return _png(figure)


@comparison_figures.register('fig:methods-scale')
def methods_scale() -> bytes:
    """Plot accuracy against mu at 1,000, 10,000, and 50,000 nodes, with one panel per size."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    methods = (sources.BASELINE, 'OSLOM', 'ego-splitting', 'CoDA')
    suites = (('lfr-om2', '1,000 nodes'), ('lfr10k', '10,000 nodes'), ('lfr50k', '50,000 nodes'))
    apply_style(width='text')
    figure, axes = plt.subplots(1, len(suites), sharey=True)
    colors = _method_colors()
    for ax, (suite, title) in zip(axes, suites, strict=True):
        scores = sources.method_scores(suite, methods=methods)
        for method in methods:
            points = [(s.mu, s.gt_omega) for s in scores if s.method == method]
            mus, means = _mean_by(points)
            is_baseline = method == sources.BASELINE
            ax.plot(
                mus,
                means,
                label=sources.printed_method(method),
                marker=METHOD_MARKERS[method],
                markersize=3.5,
                linewidth=1.6 if is_baseline else 1.1,
                linestyle='--' if is_baseline else '-',
                color=colors[method],
                zorder=1 if is_baseline else 2,
            )
            low, high = _realisation_range([(s.mu, s.gt_omega, s.stem) for s in scores if s.method == method])
            ax.fill_between(mus, low, high, color=colors[method], alpha=0.15, linewidth=0, zorder=0)
        ax.set_title(title, fontsize='medium')
        ax.set_xlim(0.05, 0.85)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel(r'Mixing parameter $\mu$')
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel(r'Accuracy, $\Omega$')
    axes[0].legend(frameon=False, fontsize='small', handletextpad=0.4, borderpad=0.2, loc='lower left')
    return _png(figure)


@comparison_figures.register('fig:timing')
def timing() -> bytes:
    """Plot runtime against graph size and against density, in two panels."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    ladder = sources.timings()
    large = sources.timing_sizes()
    density = sources.timing_density()
    degrees = list(sources.TIMING_DEGREES.values())
    _small, big = sources.TIMING_DENSITY_SIZES
    apply_style(width='text')
    figure, (left, right) = plt.subplots(1, 2)
    colors = _method_colors()
    plotted: list[float] = []
    lower_bounds: list[float] = []
    for entry in ladder:
        method = entry.method
        is_baseline = method == sources.BASELINE
        style = {
            'color': colors[method],
            'linewidth': 1.4 if is_baseline else 1.0,
            'linestyle': '--' if is_baseline else '-',
            'marker': METHOD_MARKERS[method] or 'o',
            'markersize': 3.5,
        }
        left.plot(entry.sizes, entry.seconds, label=f'{sources.printed_method(method)} ({entry.exponent:.2f})', **style)
        sizes = sources.TIMING_LARGE_SIZES
        above = [large[method][n].seconds for n in sizes]
        left.plot(
            [entry.sizes[-1], *sizes],
            [entry.seconds[-1], *above],
            color=colors[method],
            linewidth=0.8,
            linestyle=':',
            marker=None,
        )
        left.plot(
            sizes,
            above,
            linestyle='none',
            marker=style['marker'],
            markersize=3.5,
            markerfacecolor='none',
            markeredgecolor=colors[method],
        )
        cells = [density[method][(big, d)] for d in degrees]
        measured = [(d, cell.seconds) for d, cell in zip(degrees, cells, strict=True) if cell.timed_out < cell.seeds]
        right.plot([d for d, _ in measured], [v for _, v in measured], **style)
        for degree, cell in zip(degrees, cells, strict=True):
            if cell.timed_out == cell.seeds:
                last_d, last_v = measured[-1]
                right.plot([last_d, degree], [last_v, cell.timeout], color=colors[method], linewidth=0.8, linestyle=':')
                right.plot(
                    [degree],
                    [cell.timeout],
                    linestyle='none',
                    marker=style['marker'],
                    markersize=4.5,
                    markerfacecolor='none',
                    markeredgecolor=colors[method],
                )
                right.annotate(
                    '',
                    xy=(degree, cell.timeout * 4),
                    xytext=(degree, cell.timeout * 1.3),
                    arrowprops={'arrowstyle': '->', 'color': colors[method], 'linewidth': 0.9},
                )
                lower_bounds.append(cell.timeout)
        plotted.extend(v for _, v in measured)
    for ax in (left, right):
        ax.set_yscale('log')

    right.set_ylim(min(plotted) / 2, max([*plotted, *(4 * bound for bound in lower_bounds)]) * 2)
    left.set_xscale('log')
    left.set_xlabel('Nodes')
    left.set_ylabel('Seconds per run')
    left.set_title('(a)', loc='left', fontsize='medium')
    left.legend(frameon=False, fontsize='x-small', handletextpad=0.4, borderpad=0.2, loc='upper left', ncol=1)
    right.set_xticks(degrees)
    right.set_xlabel('Requested mean degree')
    right.set_ylabel(f'Seconds per run at {big:,} nodes')
    right.set_title('(b)', loc='left', fontsize='medium')
    return _png(figure)
