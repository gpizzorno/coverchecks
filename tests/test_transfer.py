"""Tests of every method on the two real datasets of the transfer comparison."""

from __future__ import annotations

from coverchecks.report import sources


def test_every_method_is_measured_on_both_corpora() -> None:
    """The five methods on both datasets, in order, and the two families after them once summarized."""
    for corpus in sources.TRANSFER_CORPORA:
        methods = [row.method for row in sources.transfer_methods(corpus)]
        c7 = [m for m in sources.TRANSFER_METHODS_ORDER if m not in sources.FAMILY_METHODS]
        assert methods[:len(c7)] == c7, corpus
        assert methods[len(c7):] == [m for m in sources.FAMILY_METHODS if m in methods], corpus
        assert methods[0] == sources.BASELINE


def test_held_out_selection_exists_only_where_there_is_more_than_one_graph() -> None:
    """email-Eu-core is one graph, so there is nothing to choose a setting on before scoring it."""
    assert all(set(row.heldout) == set(sources.TRANSFER_METRICS) for row in sources.transfer_methods('wiki-topcats'))
    assert all(not row.heldout for row in sources.transfer_methods('email-Eu-core'))


def test_held_out_never_beats_the_best_setting() -> None:
    """The best setting is chosen on the scored graphs, so it bounds any honest selection."""
    for row in sources.transfer_methods('wiki-topcats'):
        for metric, value in row.heldout.items():
            assert value <= row.best[metric] + 1e-12, (row.method, metric)


def test_oslom_is_measured_at_three_depths_over_its_whole_grid() -> None:
    oslom = next(row for row in sources.transfer_methods('wiki-topcats') if row.method == 'OSLOM')
    depths = sources.oslom_depth_accuracy('wiki-topcats')
    assert list(depths) == ['3/3', '10/50', '20/50']
    # the grid of the planted comparison, 13 thresholds by eight coverages a depth, and the three thresholds below it
    # that close the lower edge where OSLOM's selection lay
    assert sources.oslom_low_thresholds() == (0.0025, 0.005, 0.01)
    assert oslom.settings == (13 + 3) * 8 * len(depths)


def test_the_new_campaign_leaves_the_published_comparison_alone() -> None:
    """`tab:transfer` reads `methods`, to which the transfer campaign adds only a held-out reading."""
    for corpus in sources.TRANSFER_CORPORA:
        assert {row.method for row in sources.transfer(corpus)} == {'SLPA', 'OSLOM'}, corpus
