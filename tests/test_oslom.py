"""Tests for the OSLOM wrapper.

OSLOM is an external binary from the authors' distribution, so the parsing and translation tests always run and the
behaviour tests are skipped when the binary has not been built. OSLOM reports no module that is not significant
against its configuration-model null, so an empty cover is a correct answer, not a failure.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import networkx as nx
import pytest

from coverchecks.methods.oslom import (
    DEFAULT_BINARY,
    UNDIRECTED_BINARY,
    OslomNotBuiltError,
    OslomWrongPlatformError,
    _parse_tp,
    _write_edgelist,
    binary_for,
    is_undirected,
    oslom,
    oslom_levels,
)

needs_binary = pytest.mark.skipif(
    not DEFAULT_BINARY.exists(),
    reason=f'OSLOM binary not built at {DEFAULT_BINARY}',
)
# for a fully reciprocated graph, which `coverchecks.methods.oslom` runs with `oslom_undir`
needs_undirected_binary = pytest.mark.skipif(
    not UNDIRECTED_BINARY.exists(),
    reason=f'oslom_undir not built at {UNDIRECTED_BINARY}; run scripts/build_oslom.sh',
)


# ---------------------------------------------------------------------------
# translation to and from OSLOM's file formats
# ---------------------------------------------------------------------------


def test_tp_parsing_handles_the_module_header_format(tmp_path: Path) -> None:
    """OSLOM writes a `#module` header, then that module's members on the following line."""
    tp = tmp_path / 'tp'
    tp.write_text(
        '#module 0 size: 3 bs: 6.2e-15\n'
        '0 1 2 \n'
        '#module 1 size: 2 bs: 0.024\n'
        '2 3 \n',
    )

    communities = _parse_tp(tp, dict(enumerate('abcd')))

    assert communities == {0: ['a', 'b', 'c'], 1: ['c', 'd']}


def test_tp_parsing_returns_empty_when_oslom_found_nothing(tmp_path: Path) -> None:
    """A missing or empty tp file means no significant modules, not an error."""
    assert _parse_tp(tmp_path / 'absent', {}) == {}
    (tmp_path / 'tp').write_text('')
    assert _parse_tp(tmp_path / 'tp', {}) == {}


def test_edgelist_uses_contiguous_integer_ids_and_drops_self_loops(tmp_path: Path) -> None:
    """OSLOM reads only integer node ids, so other labels are mapped to them and back."""
    graph = nx.DiGraph([('alpha', 'beta'), ('beta', 'gamma'), ('alpha', 'alpha')])
    index = {node: i for i, node in enumerate(graph.nodes())}
    path = tmp_path / 'network.dat'

    _write_edgelist(graph, path, None, index)
    lines = [line.split() for line in path.read_text().splitlines()]

    assert len(lines) == 2, 'the self-loop should not be written'
    assert all(token.isdigit() for line in lines for token in line)


def test_edgelist_writes_a_third_column_only_when_weighted(tmp_path: Path) -> None:
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', weight=2.5)
    index = {'a': 0, 'b': 1}

    _write_edgelist(graph, tmp_path / 'unweighted.dat', None, index)
    _write_edgelist(graph, tmp_path / 'weighted.dat', 'weight', index)

    assert len((tmp_path / 'unweighted.dat').read_text().split()) == 2
    assert (tmp_path / 'weighted.dat').read_text().split()[2] == '2.5'


def test_a_missing_binary_explains_how_to_build_it() -> None:
    with pytest.raises(OslomNotBuiltError, match='g\\+\\+ -o oslom_dir Sources_2_5/OSLOM_files/main_directed'):
        oslom(nx.DiGraph([(0, 1)]), binary=Path('/nonexistent/oslom_dir'))


# ---------------------------------------------------------------------------
# behaviour, when the binary is available
# ---------------------------------------------------------------------------


def _planted(n_blocks: int = 6, size: int = 60, seed: int = 3) -> nx.DiGraph:
    """Build planted blocks large enough for OSLOM's significance test to find, joined in a ring by four arcs each."""
    import random  # noqa: PLC0415

    rng = random.Random(seed)
    graph = nx.DiGraph()
    for b in range(n_blocks):
        base = b * size
        for i in range(size):
            for j in range(size):
                if i != j and rng.random() < 0.15:
                    graph.add_edge(base + i, base + j, weight=1.0)
    for b in range(n_blocks):
        for _ in range(4):
            graph.add_edge(b * size + rng.randrange(size),
                           ((b + 1) % n_blocks) * size + rng.randrange(size), weight=1.0)
    return graph


@pytest.mark.oslom
@needs_binary
def test_planted_blocks_are_recovered() -> None:
    graph = _planted()

    cover = oslom(graph, runs=3, higher_runs=3, seed=42)

    assert cover, 'OSLOM found no significant modules on clearly planted structure'
    sizes = sorted(len(v) for v in cover.values())
    assert len(cover) == 6, f'expected six planted blocks, got sizes {sizes}'


@pytest.mark.oslom
@needs_binary
def test_arbitrary_node_labels_survive_the_round_trip() -> None:
    """The wrapper relabels to integers for OSLOM and restores the caller's own ids."""
    graph = nx.relabel_nodes(_planted(n_blocks=4, size=50), lambda n: f'node-{n}')

    cover = oslom(graph, runs=3, higher_runs=3, seed=42)

    returned = {node for members in cover.values() for node in members}
    assert returned, 'no modules found'
    assert returned <= set(graph.nodes())
    assert all(isinstance(node, str) for node in returned)


@pytest.mark.oslom
@needs_undirected_binary
def test_small_dense_blocks_are_still_recovered() -> None:
    """Four blocks of twelve, small for a significance-based method, are recovered.

    The binary's log reports "Partitions found: 0" on this graph, but for a higher hierarchical level, and level 0
    (`tp`) holds all four blocks.
    """
    graph = nx.DiGraph()
    for b in range(4):
        for i in range(12):
            for j in range(12):
                if i != j:
                    graph.add_edge(b * 12 + i, b * 12 + j)

    assert sorted(len(v) for v in oslom(graph, runs=1, higher_runs=1, seed=42).values()) == [12] * 4


@pytest.mark.oslom
@needs_undirected_binary
def test_higher_hierarchical_levels_are_reachable_and_may_be_empty() -> None:
    """`level` picks which of OSLOM's hierarchy files to read, and the upper ones can be empty."""
    graph = nx.DiGraph()
    for b in range(4):
        for i in range(12):
            for j in range(12):
                if i != j:
                    graph.add_edge(b * 12 + i, b * 12 + j)

    assert isinstance(oslom(graph, runs=1, higher_runs=1, level=1, seed=42), dict)


@pytest.mark.oslom
@needs_binary
def test_min_community_size_is_enforced() -> None:
    graph = _planted()

    assert all(len(v) >= 20 for v in oslom(graph, runs=3, higher_runs=3,
                                          min_community_size=20, seed=42).values())


def test_a_binary_for_the_wrong_platform_is_named_as_such(tmp_path: Path) -> None:
    """A build for another platform raises `OslomWrongPlatformError`, not a bare `Exec format error`.

    The failure is re-raised from a worker process, where a bare error would point at `concurrent.futures`.
    """
    # executable bytes that are not a loadable image and do not start with `#!`, since the kernel would read that as
    # a shebang and raise ENOENT for the missing interpreter instead of ENOEXEC
    fake = tmp_path / 'oslom_dir'
    fake.write_bytes(b'\x00\x01\x02\x03 not a loadable image')
    fake.chmod(0o755)

    with pytest.raises(OslomWrongPlatformError, match=r'build_oslom\.sh'):
        oslom(nx.path_graph(6).to_directed(), binary=fake)


def test_the_wrong_platform_error_names_the_tools_variable(tmp_path: Path) -> None:
    """The error also names the variable that points the wrapper at another build."""
    fake = tmp_path / 'oslom_dir'
    fake.write_bytes(b'\x00\x01\x02\x03 not a loadable image')
    fake.chmod(0o755)

    with pytest.raises(OslomWrongPlatformError, match=r'COVERCHECKS_TOOLS'):
        oslom(nx.path_graph(6).to_directed(), binary=fake)


@pytest.mark.oslom
@needs_binary
def test_the_weighted_null_model_is_reachable() -> None:
    """Passing `weight` switches OSLOM from `-uw` to `-w`, its weighted null model."""
    import random  # noqa: PLC0415

    rng = random.Random(11)
    graph = _planted()
    for u, v in graph.edges():
        graph[u][v]['weight'] = rng.choice([0.1, 1.0, 10.0])

    weighted = oslom(graph, weight='weight', runs=3, higher_runs=3, seed=42)

    assert weighted, 'the weighted null model produced nothing'


@pytest.mark.oslom
@needs_binary
def test_the_weighted_null_model_recovers_structure_that_is_only_in_the_weights() -> None:
    """`-w` reads the weights rather than merely accepting them.

    The communities are planted in the weights alone, on an Erdos-Renyi topology with block membership `node % 4`,
    so the weighted configuration finds them and the unweighted configuration does not.
    """
    import networkx as nx  # noqa: PLC0415

    from coverchecks.scoring import _score_against_reference  # noqa: PLC0415

    n_blocks = 4
    graph = nx.gnp_random_graph(400, 0.05, seed=7, directed=True)
    block = {node: node % n_blocks for node in graph.nodes()}
    for u, v in graph.edges():
        graph[u][v]['weight'] = 10.0 if block[u] == block[v] else 0.1

    truth: dict[int, list[int]] = {}
    for node, label in block.items():
        truth.setdefault(label, []).append(node)
    nodes = sorted(graph.nodes())

    weighted = oslom(graph, weight='weight', runs=5, higher_runs=5, seed=42)
    unweighted = oslom(graph, weight=None, runs=5, higher_runs=5, seed=42)

    weighted_omega = _score_against_reference(weighted, truth, nodes)['omega']
    unweighted_omega = _score_against_reference(unweighted, truth, nodes)['omega']

    assert weighted_omega > 0.9, f'-w did not read the weights: Omega {weighted_omega}'
    assert unweighted_omega < 0.1, (
        f'-uw scored {unweighted_omega} on weight-only structure, so this graph does not '
        f'isolate the weight channel and the comparison proves nothing'
    )


# ---------------------------------------------------------------------------
# vendoring
# ---------------------------------------------------------------------------
#
# oslom.org's tarball has changed without a change of version, so the build is pinned by SHA256 in two places,
# the expected value in `scripts/build_oslom.sh` and the provenance record in `vendor/oslom/README.md`

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BUILD_SCRIPT = _REPO_ROOT / 'scripts' / 'build_oslom.sh'
_VENDOR_README = _REPO_ROOT / 'vendor' / 'oslom' / 'README.md'
_PINNED_SHA256 = '3d1ff087449dbb715d1f74f37a5e064d0b61bfba29d64411e4f454d407d96d5e'


def test_the_build_script_pins_the_tarball_checksum() -> None:
    """`build_oslom.sh` carries the SHA256 it verifies downloads against."""
    assert f'EXPECTED_SHA256="{_PINNED_SHA256}"' in _BUILD_SCRIPT.read_text()


def test_the_vendor_record_pins_the_same_checksum() -> None:
    assert _PINNED_SHA256 in _VENDOR_README.read_text()


def test_the_build_script_prefers_the_vendored_tarball_over_the_network() -> None:
    body = _BUILD_SCRIPT.read_text()
    assert 'VENDORED="$REPO_ROOT/vendor/oslom/OSLOM2.tar.gz"' in body
    # the vendored copy is read only when no override is given, and before any download
    assert body.index('if [[ -z "$TARBALL" && -f "$VENDORED" ]]') < body.index('Downloading $URL')


def test_the_vendored_archive_is_not_committed() -> None:
    """OSLOM ships with no licence, so only the archive's provenance is tracked (`vendor/oslom/README.md`)."""
    ignore_rules = (_REPO_ROOT / '.gitignore').read_text()
    assert 'vendor/oslom/*.tar.gz' in ignore_rules


def test_only_the_first_hierarchical_level_is_ever_read() -> None:
    r"""The higher-level count is inert because only level 0 is read, a property of the call site.

    `coverchecks.methods.oslom.oslom` defaults to `level=0` and parses OSLOM's `tp`, and nothing in the pipeline opens
    `tp1` or above, the files the higher-level runs produce.
    """
    assert inspect.signature(oslom).parameters['level'].default == 0

    # one call site forwards a level, whatever the sweep's parameter dictionary holds
    # nothing puts a level in one, so every deposited cover is level 0
    forwarding, hard_coded = [], []
    for path in [*(_REPO_ROOT / 'coverchecks').rglob('*.py'), *(_REPO_ROOT / 'scripts').rglob('*.py')]:
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
            if called != 'oslom':
                continue
            asked = next((kw for kw in node.keywords if kw.arg == 'level'), None)
            if asked is None:
                continue
            (forwarding if isinstance(asked.value, ast.Call) else hard_coded).append(path)
    assert not hard_coded, hard_coded
    assert len(forwarding) == 1, forwarding

    # one exception, `scripts/eval_mall_enron.py`, reads every level through `oslom_levels` to count communities
    # per level as Mall et al. report them
    # it produces counts, never a cover either paper scores, and stays the only reader
    level_counter = _REPO_ROOT / 'scripts' / 'eval_mall_enron.py'
    grids = [*(_REPO_ROOT / 'coverchecks' / 'cluster').rglob('*.py'), *(_REPO_ROOT / 'scripts').rglob('*.py')]
    setters = [path for path in grids
               if path not in (forwarding[0], level_counter) and "'level':" in path.read_text()
               and 'oslom' in path.read_text().lower()]
    assert not setters, setters
    readers = [path for path in [*(_REPO_ROOT / 'coverchecks').rglob('*.py'), *(_REPO_ROOT / 'scripts').rglob('*.py')]
               for node in ast.walk(ast.parse(path.read_text()))
               if isinstance(node, ast.Call)
               and (getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)) == 'oslom_levels']
    assert readers == [level_counter], readers


@pytest.mark.oslom
@needs_binary
def test_every_level_comes_from_one_run() -> None:
    """`oslom_levels` reads `tp`, `tp1`, ... of a single run, and stops at the first level the binary did not write."""
    graph = _planted(n_blocks=8, size=40, seed=5)
    levels = oslom_levels(graph, runs=3, higher_runs=3, seed=42)

    assert levels, 'no level was read'
    assert all(levels), 'an empty level was returned instead of stopping'
    for k, cover in enumerate(levels):
        same = oslom(graph, runs=3, higher_runs=3, seed=42, level=k)
        assert sorted(map(sorted, cover.values())) == sorted(map(sorted, same.values()))
    assert oslom(graph, runs=3, higher_runs=3, seed=42, level=len(levels)) == {}


# ---------------------------------------------------------------------------
# undirected graphs go to oslom_undir
# ---------------------------------------------------------------------------


def _pair(weights: tuple[float, float] = (1.0, 1.0)) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_edge('a', 'b', weight=weights[0])
    graph.add_edge('b', 'a', weight=weights[1])
    graph.add_edge('b', 'c', weight=1.0)
    graph.add_edge('c', 'b', weight=1.0)
    return graph


def test_an_undirected_graph_is_one_with_every_arc_reciprocated_and_equally_weighted() -> None:
    assert is_undirected(nx.Graph([(0, 1), (1, 2)]))
    assert is_undirected(_pair())
    assert not is_undirected(nx.DiGraph([(0, 1), (1, 0), (1, 2)])), 'one arc unreciprocated'
    assert is_undirected(_pair((1.0, 3.0))), 'unweighted, the weights are not read'
    assert not is_undirected(_pair((1.0, 3.0)), 'weight'), 'weighted differently each way'
    assert not is_undirected(nx.DiGraph())


def test_the_binary_follows_the_graph_unless_one_is_named() -> None:
    assert binary_for(nx.Graph([(0, 1)])) == UNDIRECTED_BINARY
    assert binary_for(_pair()) == UNDIRECTED_BINARY
    assert binary_for(_pair((1.0, 3.0)), 'weight') == DEFAULT_BINARY
    assert binary_for(nx.DiGraph([(0, 1), (1, 2)])) == DEFAULT_BINARY
    assert binary_for(nx.Graph([(0, 1)]), binary=DEFAULT_BINARY) == DEFAULT_BINARY


def test_an_undirected_edge_list_has_each_edge_once(tmp_path: Path) -> None:
    for graph in (nx.Graph([('a', 'b'), ('b', 'c')]), _pair()):
        index = {node: i for i, node in enumerate(graph.nodes())}
        _write_edgelist(graph, tmp_path / 'network.dat', 'weight', index, undirected=True)
        lines = [tuple(line.split()) for line in (tmp_path / 'network.dat').read_text().splitlines()]
        assert len(lines) == 2
        assert {frozenset(line[:2]) for line in lines} == {frozenset(('0', '1')), frozenset(('1', '2'))}


@pytest.mark.oslom
def test_oslom_undir_refuses_a_directed_graph() -> None:
    if not UNDIRECTED_BINARY.exists():
        pytest.skip('oslom_undir not built')  # ty: ignore[too-many-positional-arguments]
    with pytest.raises(ValueError, match='needs an undirected graph'):
        oslom(nx.DiGraph([(0, 1), (1, 2)]), binary=UNDIRECTED_BINARY)


@pytest.mark.oslom
@needs_undirected_binary
def test_an_undirected_planted_partition_is_recovered_without_invented_overlap() -> None:
    """`oslom_undir` recovers this graph's partition exactly, which `oslom_dir` on two arcs per edge does not.

    Run that way, `oslom_dir -uw` puts the graph's 1,000 nodes into about 1,100 memberships.
    """
    from coverchecks.benchmarks.lfr_undirected import generate_lfr_undirected  # noqa: PLC0415
    from coverchecks.metrics.normalized_mutual_information import danon_nmi  # noqa: PLC0415

    benchmark = generate_lfr_undirected(tau1=2, tau2=1, mu=0.1, average_degree=15,
                                        min_community=10, max_community=50, seed=42)
    graph = benchmark.graph.to_undirected(reciprocal=True)

    cover = oslom(graph, seed=42)

    assert sum(len(members) for members in cover.values()) == graph.number_of_nodes()
    assert danon_nmi(benchmark.ground_truth, cover) > 0.99
