"""Empirical edge-weight samples, from which the real-weight suite draws its weights."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

# location of samples
# under the data directory
WEIGHT_SAMPLES_DIR = 'weight-samples'


def digest(values: list[float]) -> str:
    """Return the SHA-256 of a sorted multiset, as its canonical JSON."""
    return hashlib.sha256(json.dumps(sorted(values)).encode('utf-8')).hexdigest()


def load_weight_sample(name: str, data_dir: str | Path = 'data') -> list[float]:
    """Read a stored weight sample back, checking its digest.

    Raises:
        FileNotFoundError: if the sample has not been built.
        ValueError: if the stored values no longer match their recorded digest.

    """
    path = Path(data_dir) / WEIGHT_SAMPLES_DIR / f'{name}.json.gz'
    if not path.exists():
        msg = f'{path} not found; build it with: python scripts/build_weight_samples.py --corpus {name}'
        raise FileNotFoundError(msg)
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        payload = json.load(handle)
    values = [float(v) for v in payload['values']]
    if digest(values) != payload['sha256']:
        msg = f'{path}: the stored values do not match their recorded digest'
        raise ValueError(msg)
    return values
