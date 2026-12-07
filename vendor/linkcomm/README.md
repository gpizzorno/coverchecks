# Vendored linkcomm Source

`coverchecks/methods/link_communities.py` reimplements link communities (Ahn, Bagrow, and Lehmann 2010) in the directed form of the R package `linkcomm` (Kalinka and Tomancak 2011), because the package's clustering cannot reach the planted suites at 10,000 nodes and above. The package is the reference for the reimplementation's checks (`tests/test_link_communities.py`, `scripts/check_link_communities.py`). It was archived on CRAN on 2025-07-10, and the tarball is its only durable copy.

`scripts/build_linkcomm_rlib.sh` installs it from this tarball into `rlib/` in the tools folder, the library used by WECAN, and writes `rlib/LINKCOMM_MANIFEST.json` there. Any missing CRAN dependency of the package (`igraph`, `RColorBrewer`, and `dynamicTreeCut`) is installed as a binary. R offers no binaries on Linux, so there the script runs only once those three are installed.

| | |
|---|---|
| file | `linkcomm-8ab2ff109ec752f80e4b308fbf84f1a3a1ebf8eb.tar.gz` |
| size | 3,254,498 bytes |
| SHA256 | `261364f55d99d35ab3332228dde0d3aacb7ce1ac52148613d3e0cf3705bb9f89` |
| retrieved | 2026-10-28, from <https://github.com/alextkalinka/linkcomm>, the head of its default branch |
| commit | `8ab2ff109ec752f80e4b308fbf84f1a3a1ebf8eb` (2025-06-22) |
| version | 1.0-15 |
| licence | GPL (>= 2), as its `DESCRIPTION` states, with no copy in the archive (`COPYING` here is version 2's text) |

The tarball is the authors' code, unmodified, under the GNU GPL (version 2 or later). The licence is stated in its `DESCRIPTION` as `GPL (>= 2)`, but the tarball carries no copy of it, so `COPYING` beside it is the text of version 2 distributed with R (`share/licenses/GPL-2`).

The reimplementation takes the following from the code, rather than from the application note: `edge.duplicates` drops one arc of every reciprocated pair, by default and in directed mode, because the directed similarity cannot score two arcs on one pair; the partition density is Ahn et al.'s undirected formula; the main function drops clusters of two links (`removetrivial`) while `newLinkCommsAt` keeps them; and the in-memory path, run by the reference with `hcmethod = 'single'` and a raised `edglim`, is limited by R's `hclust` to 65,536 links.
