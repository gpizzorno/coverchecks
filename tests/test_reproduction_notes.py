"""`docs/reproduction.md` against the code: the OSLOM build, the combination identifier, and the level read."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from research_helpers.sweep import combination_id

from coverchecks.methods.oslom import oslom as run_oslom_impl


def _reproduction() -> str:
    """Return the reproduction notes, `docs/reproduction.md`."""
    return (Path(__file__).resolve().parents[1] / 'docs' / 'reproduction.md').read_text()


def test_the_appendix_names_the_oslom_build_the_results_came_from() -> None:
    """The reproduction notes name the OSLOM version the build script fetches."""
    script = (Path(__file__).resolve().parents[1] / 'scripts' / 'build_oslom.sh').read_text()
    assert 'OSLOM2.tar.gz' in script
    assert 'EXPECTED_SHA256=' in script, 'the appendix claims a digest is recorded beside it'
    assert 'OSLOM 2.5' in _reproduction()


def test_the_combination_id_length_claim_matches_the_implementation() -> None:
    """The reproduction notes give the identifier's length, 12 characters, which traces a result row to a cover."""
    assert len(combination_id({'a': 1, 'b': 'x'})) == 12
    assert '12-character identifier' in _reproduction()


def test_only_the_first_hierarchical_level_is_ever_read() -> None:
    r"""The higher-level count is inert because only level 0 is read, a property of the call site.

    `coverchecks.methods.oslom.oslom` defaults to `level=0` and parses OSLOM's `tp`, and nothing in the pipeline opens
    `tp1` or above, the files the higher-level runs produce.
    """
    assert inspect.signature(run_oslom_impl).parameters['level'].default == 0

    # one call site forwards a level, whatever the sweep's parameter dictionary holds
    # nothing puts a level in one, so every deposited cover is level 0
    root = Path(__file__).parent.parent
    forwarding, hard_coded = [], []
    for path in [*(root / 'coverchecks').rglob('*.py'), *(root / 'scripts').rglob('*.py')]:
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
    level_counter = root / 'scripts' / 'eval_mall_enron.py'
    grids = [*(root / 'coverchecks' / 'cluster').rglob('*.py'), *(root / 'scripts').rglob('*.py')]
    setters = [path for path in grids
               if path not in (forwarding[0], level_counter) and "'level':" in path.read_text()
               and 'oslom' in path.read_text().lower()]
    assert not setters, setters
    readers = [path for path in [*(root / 'coverchecks').rglob('*.py'), *(root / 'scripts').rglob('*.py')]
               for node in ast.walk(ast.parse(path.read_text()))
               if isinstance(node, ast.Call)
               and (getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)) == 'oslom_levels']
    assert readers == [level_counter], readers
