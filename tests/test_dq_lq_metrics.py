"""Tests for DQ and LQ on small directed graphs."""

import networkx as nx

from coverchecks.metrics.directed_modularity import directed_modularity
from coverchecks.metrics.linkrank_modularity import linkrank_modularity


def test_directed_modularity_simple():
    """Two directed 3-cycles joined by two arcs score a positive DQ, below that of the cycles alone."""
    G = nx.DiGraph()

    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # cycle in community 1
        ],
    )

    G.add_edges_from(
        [
            (3, 4),
            (4, 5),
            (5, 3),  # cycle in community 2
        ],
    )

    G.add_edges_from(
        [
            (1, 3),
            (4, 0),  # inter-community
        ],
    )

    communities = {
        0: [0, 1, 2],
        1: [3, 4, 5],
    }

    dq = directed_modularity(G, communities)

    print(f'Simple Graph DQ: {dq:.4f}')
    print(f'  Total edges: {G.number_of_edges()}')
    print('  Internal edges in comm 1: 3')
    print('  Internal edges in comm 2: 3')
    print('  Inter-community edges: 2')

    assert dq > 0, f'Expected positive DQ for clear communities, got {dq}'

    # without the inter-community edges the same communities score higher
    perfect_communities = {
        0: [0, 1, 2],
        1: [3, 4, 5],
    }
    G_perfect = nx.DiGraph()
    G_perfect.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    dq_perfect = directed_modularity(G_perfect, perfect_communities)

    print(f'Perfect Graph DQ: {dq_perfect:.4f}')
    assert dq_perfect > dq, 'Perfect communities should have higher DQ'

    print('✓ Directed modularity test passed\n')


def test_linkrank_modularity_simple():
    """The same graph scores a positive LQ, below that of the cycles alone."""
    G = nx.DiGraph()
    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # community 1
            (3, 4),
            (4, 5),
            (5, 3),  # community 2
            (1, 3),
            (4, 0),  # inter-community
        ],
    )

    communities = {
        0: [0, 1, 2],
        1: [3, 4, 5],
    }

    lq = linkrank_modularity(G, communities, alpha=0.85)

    print(f'Simple Graph LQ: {lq:.4f}')

    assert lq > 0, f'Expected positive LQ for clear communities, got {lq}'

    # without the inter-community edges the same communities score higher
    G_perfect = nx.DiGraph()
    G_perfect.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    lq_perfect = linkrank_modularity(G_perfect, communities, alpha=0.85)

    print(f'Perfect Graph LQ: {lq_perfect:.4f}')
    assert lq_perfect > lq, 'Perfect communities should have higher LQ'

    print('✓ LinkRank modularity test passed\n')


def test_random_partition():
    """A partition that splits both cycles scores a lower DQ and LQ than the partition into the cycles."""
    G = nx.DiGraph()
    G.add_edges_from(
        [
            (0, 1),
            (1, 2),
            (2, 0),  # community 1
            (3, 4),
            (4, 5),
            (5, 3),  # community 2
        ],
    )

    random_communities = {
        0: [0, 1, 3],
        1: [2, 4, 5],
    }

    good_communities = {
        0: [0, 1, 2],
        1: [3, 4, 5],
    }

    dq_random = directed_modularity(G, random_communities)
    dq_good = directed_modularity(G, good_communities)

    lq_random = linkrank_modularity(G, random_communities)
    lq_good = linkrank_modularity(G, good_communities)

    print(f'Random partition DQ: {dq_random:.4f}, LQ: {lq_random:.4f}')
    print(f'Good partition DQ: {dq_good:.4f}, LQ: {lq_good:.4f}')

    assert dq_good > dq_random, 'Good partition should have higher DQ'
    assert lq_good > lq_random, 'Good partition should have higher LQ'

    print('✓ Random partition test passed\n')


def test_empty_graph():
    """An empty graph scores zero on both measures."""
    G = nx.DiGraph()
    communities = {}

    dq = directed_modularity(G, communities)
    lq = linkrank_modularity(G, communities)

    print(f'Empty graph DQ: {dq:.4f}, LQ: {lq:.4f}')
    assert dq == 0.0, 'Empty graph should have DQ of 0'
    assert lq == 0.0, 'Empty graph should have LQ of 0'

    print('✓ Empty graph test passed\n')


if __name__ == '__main__':
    print('Testing Directed Modularity (DQ) and LinkRank Modularity (LQ)\n')
    print('=' * 60)

    test_directed_modularity_simple()
    test_linkrank_modularity_simple()
    test_random_partition()
    test_empty_graph()

    print('=' * 60)
    print('All tests passed! ✓')
