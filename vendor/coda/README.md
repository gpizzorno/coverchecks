# Vendored SNAP Source, for CoDA

`coverchecks/methods/coda.py` runs CoDA (Yang, McAuley, and Leskovec 2014), the directed form of the affiliation-graph model behind BigCLAM, through the authors' own library: SNAP's `snap-adv/agmdirected.{h,cpp}` (class `TCoda`), which has had no change since 2014-03 and has no port in Python, R, or cdlib. SNAP is still hosted, but the only durable copy is the tarball itself.

`scripts/build_coda.sh` builds `coda/coda_coverchecks` in the tools folder (and the stock driver, `coda_stock`, to check that this project's driver reproduces it) from this tarball and `coda_coverchecks.cpp`, after checking the SHA-256.

| | |
|---|---|
| file | `snap-6924a035aabd1ce0a547b94e995e142f29eb5040.tar.gz` |
| size | 7,553,186 bytes |
| SHA256 | `b5c4af8ad405e734035045eff7acea690c55a84d407aef85e1f37c043b8d7d1e` |
| retrieved | 2026-11-04, from <https://codeload.github.com/snap-stanford/snap/tar.gz/6924a035aabd1ce0a547b94e995e142f29eb5040> |
| licence | SNAP's BSD-style licence (the archive carries `License.txt`) |

The tarball is the authors' code, unmodified, under SNAP's BSD-style licence (`License.txt` inside it, copyright Jure Leskovec), which permits redistribution with the notice retained.

**`coda_coverchecks.cpp` is this project's**, not the authors'. It replaces only their driver, `examples/coda/coda.cpp`, and its header lists the five ways it differs: an explicit seed, an explicit list of K for held-out selection, a choice between the stock driver's shifted call to `TCoda::FindComsByCV` and the call it evidently meant, one output line per community with its out-members and in-members together (the stock driver writes them to two files, sorted and filtered separately), and a one-fit mode for splitting selection across cluster jobs. The library calls after selection are the stock driver's. With `-cv:stock` and the stock list of K it reproduced the stock driver's held-out likelihoods to the printed digit and its out- and in-sets (checked on 2026-11-04).
