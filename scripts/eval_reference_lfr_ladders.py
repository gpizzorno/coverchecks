#!/usr/bin/env python3
"""Walk the validation ladders on LFR graphs from the authors' own generator.

python scripts/eval_reference_lfr_ladders.py          # runs/reference_lfr_ladders.json

"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx

from coverchecks.benchmarks.lfr import LFRBenchmark, load_lfr
from coverchecks.tools import tools_dir

ROOT = Path(__file__).resolve().parents[1]
TARBALL = ROOT / 'vendor' / 'lfr' / 'directed_networks.tar.gz'
EXPECTED_SHA256 = '0902da6fe9aafd3b7077eb6e678cbb2fa41142a6dab1bed44ce805418e68be0a'
BUILD = tools_dir() / 'lfr_reference'
SUITE = ROOT / 'data' / 'lfr-benchmarks'
SEED = 42


def _validation() -> Any:
    spec = importlib.util.spec_from_file_location('qv', Path(__file__).parent / 'validate_quality_measures.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules['qv'] = module
    spec.loader.exec_module(module)
    return module


def build() -> Path:
    """Unpack and compile the vendored package, and return the binary."""
    digest = hashlib.sha256(TARBALL.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        msg = f'{TARBALL} hashes to {digest}, not the vendored {EXPECTED_SHA256}: a different generator'
        raise SystemExit(msg)
    binary = BUILD / 'directed_networks' / 'benchmark'
    if not binary.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        with tarfile.open(TARBALL) as archive:
            archive.extractall(BUILD, filter='data')
        subprocess.run(['make'], cwd=binary.parent, check=True, capture_output=True)
    return binary


def generate(binary: Path, params: dict[str, Any], workdir: Path) -> LFRBenchmark:
    """Run the reference generator once at the suite's parameters and read its two files."""
    (workdir / 'time_seed.dat').write_text(f'{SEED}\n')
    command = [
        str(binary),
        '-N',
        str(params['n_nodes']),
        '-k',
        f'{params["average_degree"]:g}',
        '-maxk',
        str(params['max_degree']),
        '-mu',
        f'{params["mu"]:g}',
        '-t1',
        f'{params["tau1"]:g}',
        '-t2',
        f'{params["tau2"]:g}',
        '-minc',
        str(params['min_community']),
        '-maxc',
        str(params['max_community']),
        '-on',
        str(params['on']),
        '-om',
        str(params['om'] if params['on'] else 0),
    ]
    done = subprocess.run(command, cwd=workdir, check=True, capture_output=True, text=True)
    graph = nx.DiGraph()
    truth: dict[int, list[int]] = {}
    for line in (workdir / 'community.dat').read_text().splitlines():
        node, *memberships = (int(token) for token in line.split())
        graph.add_node(node)
        for community in memberships:
            truth.setdefault(community, []).append(node)
    for line in (workdir / 'network.dat').read_text().splitlines():
        source, target = (int(token) for token in line.split())
        graph.add_edge(source, target)
    warnings = [line for line in done.stdout.splitlines() if 'warning' in line.lower()]
    return LFRBenchmark(
        graph=graph,
        ground_truth=truth,
        params={
            **params,
            'generator': 'vendor/lfr/directed_networks',
            'seed': SEED,
            'command': command[1:],
            'generator_warnings': warnings,
        },
    )


def main() -> int:
    """Generate the 36 design points with the reference generator and score the ladders on each."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=ROOT / 'runs' / 'reference_lfr_ladders.json')
    args = parser.parse_args()
    binary = build()
    qv = _validation()
    records = []
    for entry in json.loads((SUITE / 'index.json').read_text()):
        ours = load_lfr(SUITE / f'{entry["stem"]}.json.gz')
        with tempfile.TemporaryDirectory() as scratch:
            reference = generate(binary, ours.params, Path(scratch))
        stem = f'ref_{entry["stem"]}'
        record = qv.evaluate(stem, reference.graph, reference.ground_truth)
        described = reference.describe()
        record.update(
            {
                'design_stem': entry['stem'],
                'requested_mu': entry['requested_mu'],
                'overlap_pct': entry['overlap_pct'],
                'realised': described,
                'suite_realised_mu': entry['realised_mu'],
                'suite_n_edges': entry['n_edges'],
                'params': reference.params,
            },
        )
        records.append(record)
        print(
            f'  {stem:<28} k={record["true_k"]:<4} edges={reference.graph.number_of_edges():<6} '
            f'Q_ov={record["truth"]["Q_ov"]:.4f}',
            flush=True,
        )
    payload = {
        'generator': {'tarball': str(TARBALL.relative_to(ROOT)), 'sha256': EXPECTED_SHA256, 'seed': SEED},
        'records': records,
    }
    args.out.write_text(json.dumps(payload, separators=(',', ':')) + '\n')
    print(f'Wrote {len(records)} records to {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
