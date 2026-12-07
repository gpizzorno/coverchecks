# coverchecks

**Code and Results for Two Papers on Overlapping Community Detection**

[![Checks](https://github.com/gpizzorno/coverchecks/actions/workflows/checks.yml/badge.svg)](https://github.com/gpizzorno/coverchecks/actions/workflows/checks.yml)
[![Code](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-CC%20BY%204.0-blue.svg)](DATA-LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24541807.svg)](https://doi.org/10.5281/zenodo.24541807)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24752226.svg)](https://doi.org/10.5281/zenodo.24752226)
[![arXiv](https://img.shields.io/badge/arXiv-2611.39161-b31b1b.svg)](https://arxiv.org/abs/2611.39161)
[![arXiv](https://img.shields.io/badge/arXiv-2612.01791-b31b1b.svg)](https://arxiv.org/abs/2612.01791)

This repository is a companion to the following papers:

- *Quality, Stability, and Selection: Testing the Criteria Used to Evaluate Overlapping Community Detection* ([arXiv:2611.39161](https://arxiv.org/abs/2611.39161))
- *Covers and Partitions: Overlapping Community Detection on Directed Graphs* ([arXiv:2612.01791](https://arxiv.org/abs/2612.01791))

The `coverchecks` package holds the detection methods, the measures, the harness that ran the parameter sweeps, and the code that writes every table and figure in the papers.

- **Methods:** seven overlapping methods (OSLOM, SLPA, ego-splitting, CD-DAWN, CPMd, LinkCommunities, CoDA) | a partition baseline, [Leiden](https://github.com/vtraag/leidenalg) | two controls, Infomap and the degree-corrected stochastic block model (DC-SBM)
- **Graphs:** ten [planted suites](data/README.md) of 1,000-node directed graphs, and the main suite again at 10,000 nodes, and at 50,000 nodes up to a mixing of 0.6 | six [real networks](data/README.md)
- **Results:** 46 tables and nine figures across both papers, rebuilt from [`runs/`](runs/) and checked byte for byte ([Quick Start](#quick-start))
- **Compute:** 172,197 core-hours of cluster jobs
- **Deposit:** the manifest and per-run table of every sweep, the covers retained for every scored run, every realization of the planted suites, and the scheduler logs @ [10.5281/zenodo.24541807](https://doi.org/10.5281/zenodo.24541807)

## Findings

*Quality, Stability, and Selection* (the **criteria paper**) tests the three criteria used to evaluate overlapping community detection, on benchmark graphs with a known correct cover.

- None of four quality measures could reliably rank covers of different granularity (Section 4).
- Stability tracked accuracy only while communities were being recovered. It could stay high after detection failed, because a method that finds nothing can return the same structureless cover every time (Section 5).
- Accuracy depended on the selection protocol, the rule that reduces a method's runs to one score per graph. On the same runs, the protocol could decide the comparison between methods (Section 6).
- Agreement amongst quality measures, or between them and stability, is not independent evidence of a good cover, because both respond to the cover's shape (Sections 7 and 8.1).
- Four safeguards are proposed: a protocol for validating a measure, a bar on comparing covers of different granularity with these measures, stability reported with a description of the cover, and methods always compared under a single selection protocol (Section 10).

<details>
<summary><b>Abstract</b></summary>

<br>

Methods for detecting overlapping communities return covers, in which communities may share members. They are evaluated by three criteria: quality measures, which score a cover without a reference; stability, the agreement amongst covers from repeated runs; and accuracy against a reference cover. The methods have been tested at length, but the criteria far less so. This paper tests all three on benchmark graphs whose correct cover is known. Four quality measures were scored on the known cover and on versions degraded by merging communities, splitting them, or reassigning members at random. None could reliably rank covers of different granularity. For some methods, stability tracked accuracy while the communities remained detectable. After detection failed, it could remain high, because a method that finds nothing can return the same structureless cover on every run. Accuracy depended on the selection protocol, the rule that reduces a method's many runs to one score per graph. On the same runs, the protocol alone could decide which of two methods scored higher. Without a reference cover, agreement amongst quality measures has been taken as evidence of a good result. The tests show that such agreement is not independent evidence, and that adding stability does not make it so. Quality measures and stability both respond to the shape of a cover, and can agree for reasons unrelated to its correctness. Four safeguards are proposed. A quality measure should be validated against a trusted reference cover before adoption, and the four tested here should not be used to compare covers of different granularity. Stability should be reported only with a description of the cover's shape, and methods should be compared under a single selection protocol.

</details>

*Covers and Partitions* (the **comparison paper**) compares seven overlapping methods with a partition baseline, Leiden, on the same directed graphs under one selection protocol, with accuracy measured chiefly by the Omega index.

- At 1,000 nodes and about 14 arcs per node, only OSLOM outscored the baseline on average over the graphs with planted overlap at low to moderate mixing (Section 5.1).
- On the Lancichinetti–Fortunato–Radicchi (LFR) benchmark, OSLOM's covers scored below the baseline once collapsed to one membership per node, so its advantage came from the memberships it added (Section 5.3).
- The advantage persisted under a second generator and closed as overlapping nodes were given four and five memberships (Section 5.4).
- OSLOM recovered fewer than half of the planted second memberships. Its covers stood apart in the precision of the overlap they reported, not in its amount (Section 5.5).
- With a third as many arcs per node, the baseline outscored all seven methods (Section 5.6).
- At 50,000 nodes, OSLOM was overtaken by ego-splitting and was also the slowest method (Sections 5.9 and 8).
- On two real directed networks scored against node metadata, the baseline scored highest under the Omega index (Section 6).
- Edge weights lowered the mean accuracy of every method run with and without them (Section 7).

<details>
<summary><b>Abstract</b></summary>

<br>

Overlapping community detection allows a node to belong to several communities, and the additional memberships are expected to convey information that a partition cannot. Whether they do has seldom been tested, since overlapping methods have mostly been compared with one another. This paper compares seven overlapping methods with a partition baseline, Leiden, on the same directed graphs under one protocol for selecting settings, with accuracy measured chiefly by the Omega index. On planted graphs of 1,000 nodes and about 14 arcs per node, only OSLOM outscored the baseline on average over the graphs with planted overlap at low to moderate mixing. Once collapsed to one membership per node, its covers scored below the baseline on the LFR benchmark, so its advantage came entirely from the memberships it added. Yet OSLOM recovered fewer than half of the planted second memberships, and what set its covers apart from the others' was the precision of the overlap they reported, not its amount. The advantage persisted under a second generator but disappeared as overlapping nodes were given four and five memberships. With a third as many arcs per node, the baseline outscored all seven methods. At 50,000 nodes, ego-splitting overtook OSLOM, which was also the slowest method there. On two real directed networks scored against node metadata, the baseline again led under the Omega index. Edge weights lowered the mean accuracy of every method run with and without them, and OSLOM detected less overlap when it read them, even when every edge was given unit weight. An overlapping method should therefore be compared with a partition baseline under the same protocol, and preferred on grounds of accuracy only where it outscores that baseline.

</details>

Every table and figure is a file in [`build/criteria/`](build/criteria/) or [`build/comparison/`](build/comparison/). `python -m coverchecks.report.criteria --list` and `python -m coverchecks.report.comparison --list` print each one, with a line on its content.

## Quick Start

```sh
git clone https://github.com/gpizzorno/coverchecks && cd coverchecks
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'

python -m coverchecks.report.criteria --check     # the criteria paper's 21 tables and two figures
python -m coverchecks.report.comparison --check   # the comparison paper's 25 tables and seven figures
python -m pytest -n auto                          # the tests (see Tests)
```

Each `--check` renders every table and figure for the corresponding paper from `runs/` and compares the output, byte for byte, with the copy in `build/`. The process needs no detection method, no cluster, and no download, and it reports any table or figure that no longer matches its data.

The results were computed under Python 3.12 and with the dependencies pinned in [`pyproject.toml`](pyproject.toml). They depend on the pins: separate releases of `leidenalg`, for example, return different partitions of the same graph at the same seed. The sweeps ran on a cluster's Linux x86-64 nodes. On another platform, a method can return a different cover at the same seed (the criteria paper, Section 9.4).

## Using the Package

The package exists to reproduce the two papers, but three of its features can be used in other work: the [validation protocol](#validating-a-quality-measure), the [Omega index computed without enumerating pairs](#omega-without-enumerating-pairs), and the harness, which takes a function as a [new method](#adding-a-method).

### Validating a Quality Measure

The criteria paper's validation protocol (Section 4.1) asks whether a quality measure scores a planted cover above its rivals. [`validate_measure`](coverchecks/validation.py) runs the test for any callable that scores a cover on a graph.

```python
from coverchecks.benchmarks.lfr import load_lfr
from coverchecks.metrics.overlapping_modularity import modularity_ov
from coverchecks.validation import validate_measure

benchmark = load_lfr('data/lfr-benchmarks/lfr_mu30_on100_om2.json.gz')
verdict = validate_measure(modularity_ov, benchmark.graph, benchmark.ground_truth)
verdict.passes        # False
verdict.failures()    # ('merge',): the maximum is at three communities, where 22 were planted
```

The protocol builds three ladders of rival covers from the planted one, and scores two degenerate covers.

| Ladder | Rival covers | A failure means |
|---|---|---|
| Merge | The two smallest communities fused, rung by rung. | A preference for coarse covers, the signature of a resolution limit. |
| Split | The largest community divided, at random or along a sparse cut. | A preference for fine covers. |
| Noise | A growing share of memberships reassigned at random. | Insensitivity to structure. |
| Degenerate | One community, and all singletons. | An outright failure. |

Each noise level is drawn 30 times, and a rise in the mean score counts only where it exceeds two standard errors. The cost is one call of the measure for each rung and each noise draw. The comments in [`coverchecks/validation.py`](coverchecks/validation.py) give the verdict's fields.

### Omega Without Enumerating Pairs

The usual computation of the Omega index holds a count for every pair of nodes that shares a community, so its memory grows with the square of the largest community. On a cover with a very large community, that memory can reach tens to hundreds of gigabytes. [`omega_index_by_moments`](coverchecks/metrics/omega_index.py) computes the same value from binomial moments of the nodes' membership sets (criteria paper, Section 3.3). Its cost depends on the number of communities per node, not on their sizes.

```python
from coverchecks.metrics.omega_index import omega_index, omega_index_by_moments

omega_index_by_moments(cover, reference, nodes=nodes) == omega_index(cover, reference, nodes=nodes)   # True
```

[`coverchecks.diagnostics.moments_cost`](coverchecks/diagnostics.py) calculates the cost in advance.

### Adding a Method

A method is a function, with the signature `(graph, params, seed) -> {community_id: [node, ...]}`, registered in `DETECTORS` in [`coverchecks/cluster/methods.py`](coverchecks/cluster/methods.py). Everything else is shared: stability across seeds, the scores against a planted cover, the quality measures, the cover's shape, and the slicing, resuming, and collection of a sweep. A new method therefore needs only that function and a grid.

## Reproducing the Results

The results can be reproduced at three levels. The first needs only this repository, the second adds the deposit, and the third adds the built methods, the real networks, and a cluster.

**1. Every table and figure, using the results in the repository.** The two `--check` commands of the [Quick Start](#quick-start) do this. Using `--install` instead rewrites the tables and figures in `build/`.

**2. Any result file, from the deposit.** The deposit ([10.5281/zenodo.24541807](https://doi.org/10.5281/zenodo.24541807)) is downloaded, checked, and restored into the clone with the commands listed in its README. Each archive restores into one folder of the clone, `runs/`, `data/`, or `logs/`. The covers need not be unpacked, except those of `covers_37.tar.gz`, which is restored into `runs/` (`coverchecks.cover_store` reads only the `.tar.zst` archives). [`coverchecks.cover_store`](coverchecks/cover_store.py) reads each sweep's covers from its archive when they are needed, using the indices kept beside each archive, and needs `zstd` on the path. It looks for the deposit in the folder set by `COVERCHECKS_DEPOSIT`, by default `~/Deposits/coverchecks`.

```sh
export COVERCHECKS_DEPOSIT=/path/to/deposit # set COVERCHECKS_DEPOSIT
```

[`coverchecks.report.sources.PRODUCERS`](coverchecks/report/sources/) maps every result file read by a table or figure to the command that generates it. A reported number can be traced to its cover through the 12-character identifier of its parameter combination. The identifier is a hash of the parameter values alone, so it is the same however the grid was expanded and on whichever machine it ran. It is carried on the sweep's result row, appears in the job log, and names the retained cover file, `runs/<sweep>/covers/<identifier>.json`.

**3. The sweeps themselves, from the graphs.** This level needs the methods built ([Method Builds](#method-builds)), the planted suites from the deposit (`python scripts/fetch_suites.py`, [`data/README.md`](data/README.md)), the real networks ([`data/README.md`](data/README.md)), and a cluster. The jobs behind the two papers took 172,197 core-hours over 47,801 allocations, failed and timed-out jobs included. [`scripts/eval_compute_total.py`](scripts/eval_compute_total.py) computes the total from the scheduler's accounting table in the deposit's `logs.tar.gz`, and [`runs/compute_total.json`](runs/compute_total.json) records it by kind of job.

- **The harness.** `python -m coverchecks.cluster` runs parameter sweeps using the [`research-helpers`](https://github.com/gpizzorno/research-helpers) package. Its guides to [one sweep](https://gpizzorno.github.io/research-helpers/guide/sweeps.html) and to [many sweeps through few arrays](https://gpizzorno.github.io/research-helpers/guide/queues.html) cover planning, sizing, resuming, and collecting.
- **The configurations.** [`scripts/make_battery_configs.py`](scripts/make_battery_configs.py), [`make_oslom_configs.py`](scripts/make_oslom_configs.py), [`make_consensus_configs.py`](scripts/make_consensus_configs.py), and [`make_realdata_jobs.py`](scripts/make_realdata_jobs.py) write the configurations for each campaign.
- **The job templates.** Those in [`scripts/slurm/`](scripts/slurm/) carry the module, partition, and Conda environment names of the cluster they ran on (`python/3.12.5-fasrc01`, `shared`, `coverchecks`). On a different cluster, those three names would need changing. The environment is made with `conda create -n coverchecks python=3.12` and `pip install -e .` from the clone.

### Method Builds

The methods in the table below are third-party code not installable by `pip`. Scripts are provided to build each of them. Except for [graph-tool](https://graph-tool.skewed.de), which has a [Conda](https://docs.conda.io/en/latest/) environment of its own, the builds are kept in a tools folder outside the package, by default `~/.local/share/coverchecks`, or in the folder set by `$COVERCHECKS_TOOLS` ([`coverchecks/tools.py`](coverchecks/tools.py)). The package's wrappers look for each build there, regardless of how the package was installed.

| Method | Needs | Built by |
|---|---|---|
| [OSLOM](https://oslom.org/) 2.5 | Its authors' archive, downloaded and checked against the SHA-256 in [`vendor/oslom/README.md`](vendor/oslom/README.md). | [`bash scripts/build_oslom.sh`](scripts/build_oslom.sh) |
| CoDA | [SNAP](https://snap.stanford.edu/snap/)'s sources, vendored in [`vendor/coda/`](vendor/coda/), and GCC with OpenMP, selectable through `CXX`. | [`bash scripts/build_coda.sh`](scripts/build_coda.sh) |
| DC-SBM | A Conda environment of its own, with [graph-tool](https://graph-tool.skewed.de/) 3.9. | [`bash scripts/build_graph_tool_env.sh`](scripts/build_graph_tool_env.sh) |
| [WECAN](https://github.com/HaominLi7/WECAN) | R on macOS, and its authors' package, vendored in [`vendor/wecan/`](vendor/wecan/) ([`docs/wecan_setup.md`](docs/wecan_setup.md)). | [`bash scripts/build_wecan_rlib.sh`](scripts/build_wecan_rlib.sh) |
| [`linkcomm`](https://github.com/alextkalinka/linkcomm), the R reference for LinkCommunities | R on macOS, or on Linux with the package's CRAN dependencies installed, and its sources, vendored in [`vendor/linkcomm/`](vendor/linkcomm/). | [`bash scripts/build_linkcomm_rlib.sh`](scripts/build_linkcomm_rlib.sh) |

SLPA, ego-splitting, CD-DAWN, CPMd, and LinkCommunities are implemented in the package. Leiden and [Infomap](https://www.mapequation.org/infomap/) are installed by `pip`. The comparison paper's Appendix A records how each implementation was validated. In addition, [`vendor/lfr/`](vendor/lfr/) holds the reference LFR generator, built by [`scripts/eval_reference_lfr_ladders.py`](scripts/eval_reference_lfr_ladders.py).

## Tests

```sh
python -m pytest -n auto -q          # every test needing nothing besides this repository
python -m pytest -m oslom -q         # tests that need a built method: e.g. oslom, coda, wecan, or linkcomm (Method Builds)
python -m pytest -m deposit -q       # needs the deposit's archives restored (Reproducing the Results)
python -m pytest -m network -q       # needs the real networks downloaded (data/README.md)
python -m pytest -m '' -n auto -q    # run all tests
```

A test that needs a method build, the deposit, or a real network carries a marker, and runs only when that marker is selected. [`pyproject.toml`](pyproject.toml) lists the markers. A test lacking its requirements is skipped.

Continuous integration runs the linter, the type checker, the two checks of the tables and figures, and the tests.

## Repository Layout

```
coverchecks/    the package: methods, measures, sweep harness, tables and figures
scripts/        the builders of the result files, the third-party methods, and the job templates
tests/          the tests, including oracles for the published equations
build/          the tables and figures typeset by both papers
runs/           every result file read by a table or figure
data/           the planted suites' first realization and the weight samples
configs/        the configurations read by the tests, and the cluster submission scripts
vendor/         third-party sources, with their provenance and licences
docs/           notes on scripts, wiki-topcats subsamples, WECAN's installation, and conventions
```

The repository separates the results from the tables and figures rendered from them. [`runs/`](runs/) holds the result files, and [`build/`](build/) holds the tables and figures written from them. The rest of the result data from each sweep is in the deposit.

[`docs/scripts.md`](docs/scripts.md) lists every file in `scripts/` with a line on each, and [`docs/conventions.md`](docs/conventions.md) pairs the names kept by the code and the result files with the papers' terms.

### The Package

| Module | Description |
|---|---|
| [`metrics`](coverchecks/metrics/) | The accuracy indices and the quality measures. The indices are the Omega index (also computed by binomial moments), the overlapping normalized mutual information NMI_max, and F1. The measures include overlapping modularity Q_ov, directed weighted overlapping modularity Q_dwo, and LinkRank modularity Q_lr. |
| [`validation`](coverchecks/validation.py) | The criteria paper's validation protocol for a quality measure, `validate_measure`. |
| [`diagnostics`](coverchecks/diagnostics.py) | The diagnostics on a graph without a reference cover: stability, cover shape, and the quality measures. |
| [`methods`](coverchecks/methods/) | The methods: [`oslom`](coverchecks/methods/oslom.py), [`slpa`](coverchecks/methods/slpa.py), [`ego_splitting`](coverchecks/methods/ego_splitting.py), [`cd_dawn`](coverchecks/methods/cd_dawn.py), [`cpmd`](coverchecks/methods/cpmd.py), [`link_communities`](coverchecks/methods/link_communities.py), and [`coda`](coverchecks/methods/coda.py); the two partition controls, [`infomap_detector`](coverchecks/methods/infomap_detector.py) and [`dcsbm`](coverchecks/methods/dcsbm.py) ([`dcsbm_fit`](coverchecks/methods/dcsbm_fit.py) runs in graph-tool's interpreter); and [`wecan`](coverchecks/methods/wecan.py), through R. |
| [`tools`](coverchecks/tools.py) | The folder for the methods' built binaries and R libraries, outside the package. |
| [`consensus`](coverchecks/consensus.py) | Consensus clustering over repeated runs. |
| [`scoring`](coverchecks/scoring.py) | The scores of one parameter combination across its seeds. |
| [`weights`](coverchecks/weights.py) | The four forms of a graph's edge weights passed to a method: removed, as recorded, permuted, or set to a constant. |
| [`werw`](coverchecks/werw.py) | WERW-Kpath, De Meo et al.'s scheme for weighting the edges of a graph before detection. |
| [`hubs`](coverchecks/hubs.py) | Rules for placing a hub that connects many communities. |
| [`mailcorpus`](coverchecks/mailcorpus.py) | The conversion of the Enron mail corpus into a directed, timestamped edge list. |
| [`cover_store`](coverchecks/cover_store.py) | The lookup of a sweep's covers, in its run folder or in the deposit's archives. |
| [`benchmarks`](coverchecks/benchmarks/) | The planted generators (`lfr`, `sbm`, `lfr_undirected`, `ring`), the *wiki-topcats* and *DBLP* subsamples, and the weight samples. |
| [`datasets`](coverchecks/datasets.py) | The registry of named datasets, with every graph loaded by name by a sweep, script, or test, and the command that obtains any graph missing. |
| [`cluster`](coverchecks/cluster/) | The sweep harness (`python -m coverchecks.cluster`): grids, method dispatch, and aggregation, run through the sweep orchestration of research-helpers (the job runner, queues, and collection). |
| [`report`](coverchecks/report/) | The tables and figures: [`sources`](coverchecks/report/sources/), the only code that opens a result file; [`criteria`](coverchecks/report/criteria/) and [`comparison`](coverchecks/report/comparison/), each paper's tables and figures; and [`common`](coverchecks/report/common.py), shared code between the two. |

[`coverchecks/methods/wecan_run.R`](coverchecks/methods/wecan_run.R) is the R side of `wecan`, documented in [`docs/wecan_setup.md`](docs/wecan_setup.md). Table layout, figure styling, and the sweep harness's machinery come from [`research-helpers`](https://github.com/gpizzorno/research-helpers).

## Licences

- **Code.** MIT, see [`LICENSE`](LICENSE).
- **Planted suites and weight samples.** CC BY 4.0, see [`DATA-LICENSE`](DATA-LICENSE), which also states the terms of everything else under `data/` and `runs/`.
- **Vendored third-party code.** Each archive keeps its own licence. WECAN and aLSEC are under MIT, SNAP under a BSD-style licence, the reference LFR generator under the GPL, and `linkcomm` under GPL-2 or later. OSLOM carries no licence and is not redistributed. The `infomap` package, a dependency, is under the GPL.
- **Real networks.** None is redistributed, and each stays under its publisher's terms, see [`data/README.md`](data/README.md).

## Citation

[`CITATION.cff`](CITATION.cff) gives a citation for each part of the work: the papers, for their findings; this repository, for the code; and the deposit, for the data.

```bibtex
@misc{pizzorno_quality_stability_selection,
  author        = {Pizzorno, Gabriel H.},
  title         = {Quality, Stability, and Selection: Testing the Criteria Used to
                   Evaluate Overlapping Community Detection},
  year          = {2026},
  eprint        = {2611.39161},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  doi           = {10.48550/arXiv.2611.39161}
}

@misc{pizzorno_covers_and_partitions,
  author        = {Pizzorno, Gabriel H.},
  title         = {Covers and Partitions: Overlapping Community Detection on
                   Directed Graphs},
  year          = {2026},
  eprint        = {2612.01791},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SI},
  doi           = {10.48550/arXiv.2612.01791}
}

@software{pizzorno_coverchecks,
  author = {Pizzorno, Gabriel H.},
  title  = {coverchecks: Code and Results for Two Papers on Overlapping
            Community Detection},
  year   = {2026},
  url    = {https://github.com/gpizzorno/coverchecks},
  doi    = {10.5281/zenodo.24752226}
}

@dataset{pizzorno_coverchecks_deposit,
  author    = {Pizzorno, Gabriel H.},
  title     = {Run Records, Covers, and Planted Benchmarks for Two Studies of
               Overlapping Community Detection},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24541807}
}
```
