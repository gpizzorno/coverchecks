"""Module generating the criteria paper's figures."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from research_helpers.build import FIGURES, Registry
from research_helpers.figures import apply_style, subplots

from coverchecks.report import sources

if TYPE_CHECKING:
    from matplotlib.artist import Artist

from coverchecks.report.common import DETECTABLE_MU, METHOD_COLOURS, _png

criteria_figures = Registry(FIGURES)

# each figure sets its maths in the style sheet's Computer Modern (maths_font=False), like the published figures

# the marker used for each dataset on the stability panel
DATASET_MARKERS = {'Enron (internal)': 'o', 'Enron (full)': 's', 'Advogato': '^'}


@criteria_figures.register('fig:stability-debris')
def stability_debris() -> bytes:
    """Plot run-to-run stability against the share of very small communities, with one point per configuration."""
    from matplotlib.patches import Patch  # noqa: PLC0415

    arms = sources.diagnostic_arms()
    # half width (`\floatcolumn`)
    apply_style(width='column', maths_font=False)

    figure, ax = subplots()
    corpora = list(dict.fromkeys(arm.corpus for arm in arms))
    missing = {arm.corpus for arm in arms} - set(DATASET_MARKERS)
    if missing:
        msg = f'no marker for {sorted(missing)}'
        raise ValueError(msg)

    # group the arms by corpus and detector to identify weight pairs
    pairs: dict[tuple[str, str], list[sources.Arm]] = {}
    for arm in arms:
        pairs.setdefault((arm.corpus, arm.detector), []).append(arm)
    for (corpus, detector), members in pairs.items():
        if len(members) != 2:  # noqa: PLR2004
            msg = f'{corpus} {detector}: a weight pair has {len(members)} members, not two'
            raise ValueError(msg)
        first, second = members
        ax.plot(
            [first.debris_pct, second.debris_pct],
            [first.omega, second.omega],
            color=METHOD_COLOURS[detector],
            alpha=0.35,
            linewidth=0.9,
            zorder=0.5,
        )

    for arm in arms:
        colour = METHOD_COLOURS[arm.detector]
        marker = DATASET_MARKERS[arm.corpus]
        assert arm.omega is not None
        # the 95 percent seed-bootstrap interval on each configuration's Omega
        if arm.omega_interval is not None:
            low, high = arm.omega_interval
            ax.errorbar(
                arm.debris_pct,
                arm.omega,
                yerr=[[arm.omega - low], [high - arm.omega]],
                fmt='none',
                ecolor=colour,
                elinewidth=0.9,
                capsize=2,
                alpha=0.8,
                zorder=1,
            )
        # hollow marks a configuration with its Omega estimated
        # by sampling node pairs rather than enumerated
        if arm.omega_sampled:
            ax.scatter(
                arm.debris_pct,
                arm.omega,
                marker=marker,
                s=46,
                facecolors='white',
                edgecolors=colour,
                linewidths=1.3,
                zorder=2 + arm.omega,
            )
        else:
            ax.scatter(
                arm.debris_pct,
                arm.omega,
                marker=marker,
                s=46,
                color=colour,
                edgecolors='none',
                zorder=2 + arm.omega,
            )

    # the legend handles for the methods, datasets, and sampled marker
    handles: list[Artist] = [
        Patch(facecolor=METHOD_COLOURS[detector], edgecolor='none', label=detector)
        for detector in dict.fromkeys(arm.detector for arm in arms)
    ]
    # the weight-pair line closes the methods' column
    handles.append(ax.plot([], [], color='0.5', alpha=0.6, linewidth=1.0, label='Weight pair')[0])
    handles += [
        ax.scatter(
            [],
            [],
            marker=DATASET_MARKERS[corpus],
            s=40,
            color='0.35',
            edgecolors='none',
            label=sources.printed_name(corpus),
        )
        for corpus in corpora
    ]
    if any(arm.omega_sampled for arm in arms):
        handles.append(
            ax.scatter(
                [],
                [],
                marker='o',
                s=40,
                facecolors='white',
                edgecolors='0.35',
                linewidths=1.3,
                label=r'$\Omega$ sampled',
            ),
        )

    ax.set_xlabel(r'Very small communities, $\leq 5$ members (% of $k$)')
    ax.set_ylabel(r'Stability ($\Omega$ between seeds)')
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(
        handles=handles,
        frameon=False,
        loc='lower right',
        fontsize='small',
        handletextpad=0.3,
        borderpad=0.2,
        ncol=2,
        columnspacing=0.8,
    )

    return _png(figure)


# the titles for each planted family in the regime figure
REGIME_TITLES = {'lfr-om2': 'Main suite', 'lfr-om3': 'Three-membership suite', 'sbm': 'Block-model suite'}

# the line styles for each quantity in the regime figure
REGIME_STYLES = {'accuracy': '-', 'stability': '--', 'very small': ':'}

# the methods with their stability shown in the regime figure
STABILITY_METHODS = ('OSLOM', 'SLPA')


@criteria_figures.register('fig:stability-regime')
def stability_regime() -> bytes:
    """Plot accuracy, stability, and the share of very small communities by mixing parameter."""
    apply_style(width='text', maths_font=False)
    suites = list(sources.STABILITY_SUITES)
    assert set(suites) == set(REGIME_TITLES), 'every planted family needs a title'
    figure, axes = subplots(1, len(suites), sharey=True, figsize=(7.0, 2.6))
    for ax, suite in zip(axes, suites, strict=True):
        for method in STABILITY_METHODS:
            colour = METHOD_COLOURS[method]
            cells = sources.stability_regime(method, suite)
            mus = [c.mu for c in cells]
            ax.plot(
                mus,
                [c.accuracy for c in cells],
                REGIME_STYLES['accuracy'],
                color=colour,
                marker='o',
                markersize=3,
                linewidth=1.2,
                label=f'{method}, accuracy',
            )
            ax.plot(
                mus,
                [c.stability for c in cells],
                REGIME_STYLES['stability'],
                color=colour,
                marker='s',
                markersize=3,
                linewidth=1.2,
                label=f'{method}, stability',
            )
            if all(c.debris_pct is not None for c in cells) and any(c.debris_pct for c in cells):
                ax.plot(
                    mus,
                    [cast('float', c.debris_pct) / 100 for c in cells],
                    REGIME_STYLES['very small'],
                    color=colour,
                    linewidth=1.4,
                    label=f'{method}, share very small',
                )
        ax.axvline(DETECTABLE_MU, color='0.6', linewidth=0.8, zorder=0)
        ax.set_title(REGIME_TITLES[suite], fontsize='small')
        ax.set_xlabel(r'Mixing parameter $\mu$ (requested)')
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel('Mean over settings and graphs')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc='lower center',
        ncol=len(labels),
        frameon=False,
        fontsize='x-small',
        handletextpad=0.4,
        columnspacing=1.4,
        borderaxespad=0.2,
    )
    return _png(figure, rect=(0, 0.075, 1, 1))
