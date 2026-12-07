"""Parameter-grid expansion and run manifests."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# `combination_id` and `slice_bounds` are re-exported, never reimplemented
# since resuming relies on them
from research_helpers.sweep import (
    MANIFEST_NAME,
    combination_id,
    restore_tuples,
    slice_bounds,
)
from research_helpers.sweep import expand_grid as _expand_grid

from coverchecks.scoring import DEFAULT_STABILITY_METRICS

__all__ = [
    'COVERS_DIR',
    'COVERS_KEY',
    'MANIFEST_NAME',
    'PARAM_COLUMNS',
    'TUPLE_PARAMS',
    'Manifest',
    'combination_id',
    'expand_grid',
    'slice_bounds',
]

# parameters restored from lists to tuples on reading
TUPLE_PARAMS = ('target_size_range',)

# the run directory's subdirectory holding every seed's cover, one file per combination
COVERS_DIR = 'covers'
# the key of the covers in a result, written to `COVERS_DIR` rather than to the results row
COVERS_KEY = 'communities_list'

# columns that identify the configuration, put first in `results.csv`
PARAM_COLUMNS = [
    'combination_id',
    'graph_label',
    'threshold',
    'max_iterations',
    'min_community_size',
    'max_community_size',
    'target_size_range',
    'use_dlpa_weights',
    'n_seeds',
]


def expand_grid(grid: dict[str, list[Any]], graph_label: str) -> list[dict[str, Any]]:
    """Expand a parameter grid into the full Cartesian product of combinations.

    Arguments:
        grid: Mapping of parameter name -> list of values to sweep
        graph_label: Dataset label recorded on every combination

    Returns:
        List of parameter dicts, each carrying 'graph_label' and a 'combination_id', in a
        deterministic order (sorted parameter names, values in the order given)

    Raises:
        ValueError: If the grid is empty

    """
    if not grid:
        msg = 'Parameter grid is empty'
        raise ValueError(msg)
    return _expand_grid(grid, {'graph_label': graph_label}, tuple_params=TUPLE_PARAMS)


@dataclass
class Manifest:
    """The full description of a planned sweep."""

    dataset: str
    graph_label: str
    grid: dict[str, list[Any]]
    combinations: list[dict[str, Any]]
    n_seeds: int
    random_seed_base: int = 42
    n_tasks: int = 1
    dataset_options: dict[str, Any] = field(default_factory=dict)
    # run-to-run stability measures to compute
    stability_metrics: list[str] = field(default_factory=lambda: list(DEFAULT_STABILITY_METRICS))
    # persist every seed's cover to `covers/`
    keep_covers: bool = False
    # the method run by the sweep
    method: str = 'slpa'

    @property
    def n_combinations(self) -> int:
        """Total number of parameter combinations in the sweep."""
        return len(self.combinations)

    @property
    def artefact_key(self) -> str | None:
        """Return the key of the result written beside the row: the covers, if the sweep keeps them."""
        return COVERS_KEY if self.keep_covers else None

    def save(self, run_dir: Path) -> Path:
        """Write the manifest into ``run_dir``."""
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / MANIFEST_NAME
        with path.open('w') as handle:
            json.dump(asdict(self), handle, indent=2, default=list)
        return path

    @classmethod
    def load(cls, run_dir: Path) -> Manifest:
        """Read the manifest from ``run_dir``."""
        path = Path(run_dir) / MANIFEST_NAME
        if not path.exists():
            msg = f'No manifest at {path}. Run `plan` first.'
            raise FileNotFoundError(msg)
        with path.open() as handle:
            data = json.load(handle)
        data.pop('notes', None)  # free text carried by older manifests
        for combo in data['combinations']:
            restore_tuples(combo, TUPLE_PARAMS)
        return cls(**data)
