"""Command line for planning, running, and collecting the sweeps of the community detection methods.

The commands are those of `research_helpers.sweep.Sweep`, reading this project's manifests: each slice loads its
graph and reference cover afresh, and each combination is evaluated by `run_parameter_set` with the method named by
its manifest.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from research_helpers.sweep import Sweep, read_config

from coverchecks.cluster.grid import COVERS_DIR, COVERS_KEY, PARAM_COLUMNS, Manifest, expand_grid
from coverchecks.cluster.methods import run_parameter_set
from coverchecks.datasets import list_datasets, load_dataset, load_ground_truth
from coverchecks.scoring import DEFAULT_STABILITY_METRICS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import networkx as nx
    from research_helpers.sweep import SweepManifest

__all__ = ['CoverSweep', 'SliceContext', 'evaluate', 'main']

# the directory holding the datasets, unless --data-dir names another
DATA_DIR = 'data'
# the array width of a config setting no `max_tasks`
MAX_TASKS = 1000


@dataclass(frozen=True)
class SliceContext:
    """The graph, reference cover, and settings shared by every combination of one slice."""

    manifest: Manifest
    graph: nx.Graph | nx.DiGraph
    ground_truth: dict[int, list[Any]] | None
    keep_covers: bool


def evaluate(params: dict[str, Any], context: SliceContext) -> dict[str, Any]:
    """Run the sweep's method on one combination, leaving out the covers unless the sweep keeps them.

    Arguments:
        params: the combination.
        context: the slice's graph, reference cover, and manifest.

    Returns:
        The result row, holding the covers under `COVERS_KEY` only if they are kept.

    """
    manifest = context.manifest
    result = run_parameter_set(
        context.graph,
        params,
        method=manifest.method,
        n_seeds=manifest.n_seeds,
        random_seed_base=manifest.random_seed_base,
        stability_metrics=manifest.stability_metrics,
        ground_truth=context.ground_truth,
    )
    if not context.keep_covers:
        result.pop(COVERS_KEY, None)
    return result


class _MethodFilter(argparse.Action):
    """Add a `method=NAME` pair to `--where` or `--where-not` for each method named."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,  # noqa: ARG002 -- required by argparse
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,  # noqa: ARG002 -- required by argparse
    ) -> None:
        pairs = list(getattr(namespace, self.dest, None) or [])
        pairs += [('method', str(value)) for value in values or []]
        setattr(namespace, self.dest, pairs)


class CoverSweep(Sweep):
    """The sweep command line, for this project's manifests, datasets, and covers."""

    def __init__(self) -> None:
        """Create the command line, with its covers in `covers/` and its parameters first in `results.csv`."""
        super().__init__(evaluate, manifest_class=Manifest, artefacts_dir=COVERS_DIR, leading=PARAM_COLUMNS)

    def plan_config(self, config: Path | str, run_dir: Path | str, n_tasks: int | None = None) -> Manifest:  # ty: ignore[incompatible-method-override]
        """Expand a config's grid, write its manifest into `run_dir`, and return the manifest.

        Arguments:
            config: the sweep config, naming the dataset, the method, and the grid.
            run_dir: directory to hold the manifest, parts, and results.
            n_tasks: array width, overriding the config's `max_tasks`.

        Returns:
            The manifest.

        """
        settings = read_config(config)
        dataset = settings['dataset']
        graph_label = settings.get('graph_label', dataset)
        combinations = expand_grid(settings['grid'], graph_label)
        tasks = n_tasks or min(settings.get('max_tasks', MAX_TASKS), len(combinations))

        manifest = Manifest(
            dataset=dataset,
            graph_label=graph_label,
            grid=settings['grid'],
            combinations=combinations,
            n_seeds=settings.get('n_seeds', 5),
            random_seed_base=settings.get('random_seed_base', 42),
            n_tasks=max(1, min(tasks, len(combinations))),
            dataset_options=settings.get('dataset_options', {}),
            stability_metrics=list(settings.get('stability_metrics', DEFAULT_STABILITY_METRICS)),
            keep_covers=bool(settings.get('keep_covers', False)),
            method=str(settings.get('method', 'slpa')),
        )
        manifest.save(Path(run_dir))
        return manifest

    def build_context(self, manifest: SweepManifest, run_dir: Path) -> SliceContext:  # noqa: ARG002 -- the manifest and --data-dir locate the data
        """Load the slice's graph and reference cover, never shared with another slice.

        A method such as ego-splitting depends on a graph's internal order, so a graph touched by one
        slice could change another slice's answer.
        """
        sweep = cast('Manifest', manifest)
        data_dir = getattr(self.args, 'data_dir', DATA_DIR)

        print(f'Loading dataset {sweep.dataset!r} from {data_dir}', flush=True)
        graph = load_dataset(sweep.dataset, data_dir, sweep.dataset_options)
        print(f'Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges', flush=True)

        # loaded wherever it exists
        ground_truth = load_ground_truth(sweep.dataset, data_dir, sweep.dataset_options)
        if ground_truth is None:
            print('Ground truth: none for this dataset; accuracy columns will be absent', flush=True)
        else:
            members = sum(len(nodes) for nodes in ground_truth.values())
            print(f'Ground truth: {len(ground_truth)} communities, {members} memberships', flush=True)

        # the key passed to the runner by `run`: --keep-covers, or the manifest's
        key = getattr(self.args, 'artefact_key', None) or sweep.artefact_key
        return SliceContext(sweep, graph, ground_truth, keep_covers=key == COVERS_KEY)

    def add_arguments(self, commands: Mapping[str, argparse.ArgumentParser]) -> None:
        """Add the data directory, `--keep-covers`, and the selection of sweeps by method."""
        for name in ('run', 'run-units', 'estimate'):
            commands[name].add_argument('--data-dir', default=DATA_DIR, help='the directory holding the datasets')
        commands['run'].add_argument(
            '--keep-covers',
            dest='artefact_key',
            action='store_const',
            const=COVERS_KEY,
            help='persist per-seed community assignments',
        )
        commands['queue'].add_argument(
            '--method',
            nargs='+',
            dest='where',
            action=_MethodFilter,
            help='only sweeps whose manifest names one of these methods, e.g. oslom',
        )
        commands['queue'].add_argument(
            '--not-method',
            nargs='+',
            dest='where_not',
            action=_MethodFilter,
            help='leave out sweeps whose manifest names one of these methods',
        )

    def add_commands(self, commands: Any) -> dict[str, Callable[[argparse.Namespace], int]]:
        """Add `datasets`, which lists the registered datasets."""
        commands.add_parser('datasets', help='list the registered datasets')
        return {'datasets': _datasets}


def _datasets(_args: argparse.Namespace) -> int:
    """List the registered datasets."""
    for name in list_datasets():
        print(f'  {name}')
    print('\n  edgelist:<path>   ad-hoc CSV edge list with source,target columns')
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run the command, and return its exit status."""
    return CoverSweep().main(argv)


if __name__ == '__main__':
    sys.exit(main())
