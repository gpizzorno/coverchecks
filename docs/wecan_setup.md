# Installing WECAN

`coverchecks/methods/wecan.py` drives the authors' R package through `Rscript`. Neither WECAN nor its dependency `aLSEC` is on CRAN, and neither installs cleanly from a stock R on Apple Silicon.

- WECAN (Li and Sewell 2025), <https://github.com/HaominLi7/WECAN>
- aLSEC (Pham and Sewell 2024), <https://github.com/hanhtdpham/aLSEC>

## Building the library

```sh
bash scripts/build_wecan_rlib.sh
```

The script builds a private R library into `rlib/` in the tools folder (`coverchecks/tools.py`) from the commit-pinned sources in `vendor/wecan/`, applies the two local modifications of Section 3, writes `rlib/MANIFEST.json` to record what it installed, and ends with the check at the bottom of this note. Nothing is installed into the system library. `coverchecks/methods/wecan.py` uses that library if `r_libs=` or `$R_LIBS_USER` are not defined.

CRAN dependencies are installed as current binaries where those satisfy WECAN's minimum versions, and from source otherwise, so the library can be rebuilt but not reproduced bit for bit. The script was written for R 4.2.1 on `aarch64-apple-darwin20` (Apple Silicon).

## 1. Binaries first (source builds fail on Apple Silicon)

Building from source on Apple Silicon fails for two unrelated reasons, so dependencies are installed as CRAN arm64 binaries where those are recent enough.

**Fortran.** CRAN's R for arm64 macOS looks for gfortran under `/opt/R/arm64/gfortran`, which a Homebrew gfortran (`/opt/homebrew/bin/gfortran`) does not provide. Anything with Fortran in it (`mvtnorm`, `MASS`, `SparseM` and `quantreg` under `MCMCpack`, aLSEC's link, igraph's vendored ARPACK) fails to link:

```
ld: warning: search path '/opt/R/arm64/gfortran/lib' not found
```

When that tree is absent and a Homebrew gfortran exists, the script writes a Makevars file for the build alone, through `R_MAKEVARS_USER`, that points `FC`, `F77`, and `FLIBS` at the Homebrew gfortran, so that the source builds it cannot avoid still link.

**C++17.** `aricode` uses `std::exclusive_scan`, which R 4.2.1's default C++ standard on this toolchain lacks (`error: no member named 'exclusive_scan' in namespace 'std'`).

CRAN's binaries for a retired release of R are frozen at old versions (for R 4.2, RcppArmadillo 0.12.8 against WECAN's minimum of 14.2.3-1), so the script tries the binary and falls back to source when the binary is too old. It reads installed versions from the `DESCRIPTION` files on disk, because `requireNamespace` and `packageVersion` keep reporting a stale loaded copy after a reinstall, and because MASS ships with R at 7.3-57, below the 7.3-60 that Section 3 needs.

## 2. Three undeclared dependencies (which fail only when called)

Three packages are used at run time but appear in no `DESCRIPTION`, so the install can succeed but later fail to run.

| Package | Function | Used by |
|---|---|---|
| `label.switching` | `ecr()` | `WECAN::wecan()` itself, and `aLSEC::eClustaLSEC_PostProcess()` |
| `MCMCpack` | `rdirichlet()` | `aLSEC::eClustaLSEC_HMC()` |
| `truncnorm` | `rtruncnorm()` | `WECAN::wecan_sim()` (the simulator, needed only to generate test data) |

Fit cannot complete without `label.switching`, because `ecr` resolves the label-switching problem inside the main entry point.

## 3. Two local modifications

Both are applied by the script at build time, and the vendored sources are unmodified. Neither has been checked against the authors' intent.

- **MASS pin.** WECAN's `DESCRIPTION` asks for `MASS (>= 7.3-61)`. The newest MASS that CRAN serves for R 4.2.1 is `7.3-60.0.1`, which compares as older, so the pin is relaxed to `MASS (>= 7.3-60)`. Whether WECAN depends on anything new in MASS 7.3-61 is unknown.
- **C++ standard.** WECAN requests C++11, and RcppArmadillo 15's headers need C++14 or later, so the requested standard is raised to C++17.

The result is a combination of versions that the authors did not test, most conspicuously RcppArmadillo 15 against a declared minimum of 14.2.3-1. The table gives what one build on R 4.2.1 installed.

| | Installed | WECAN requests |
|---|---|---|
| RcppArmadillo | 15.6.0.1 | ≥ 14.2.3-1 |
| igraph | 2.3.3 | ≥ 2.1.4 |
| dplyr | 1.2.1 | ≥ 1.1.4 |
| LaplacesDemon | 16.1.8 | ≥ 16.1.6 |
| MASS | 7.3-60.0.1 | ≥ 7.3-61 *(relaxed)* |
| mclust | 6.1.1 | ≥ 6.1.1 |
| aricode | 1.0.3 | ≥ 1.0.3 |
| Rcpp | 1.1.2 | ≥ 1.0.0 |
| WECAN | 0.0.0.9000 | — |
| aLSEC | 0.1.0 | — |

Each build records the installed versions in `rlib/MANIFEST.json`, which should be checked before interpreting a numerical disagreement with Li and Sewell's paper as a finding about the method.

Loading the package prints eight `replacing previous import` warnings (`MASS::select` against `dplyr::select` and `LaplacesDemon::rmvt` against `mvtnorm::rmvt`, among others). They appear to be harmless.

## The noise cluster is label 1 in `Z_est`

`fit$estimates$Z_est` is the row-wise argmax column index of `Pmk_all`, which is 1-based and places the noise component first:

```r
find_clust <- function(Pmki) { return(order(Pmki, decreasing = TRUE)[1]) }
Pmk_all = matrix(0, nrow = M, ncol = (K + 1))
Pmk_all[, 1] = Pm0                          # noise
Pmk_all[non_noise_index, 2:(K + 1)] = Pmk   # the K real clusters
Z_est = apply(Pmk_all, 1, find_clust)
```

`Z_est == 1` is therefore noise, and the real clusters are `2..K+1`. The position is fixed by the model and is pinned in `coverchecks/methods/wecan.py` as `_NOISE_LABEL = 1`. Taking the noise cluster to be the highest label instead discards a real cluster and keeps the noise edges, which are scattered across the whole graph, as a community that intersects everything.

## Two defects in the released package

Both are worked around in `coverchecks/methods/wecan.py`.

**`distribution = "Poisson"` does not run.** It fails with `object 'h_phi' not found`, an undefined variable inside the package. Only `"Normal"` works.

**Raw weights overflow the evidence lower bound (ELBO) above roughly 2,000 edges.** The bound becomes `NaN`, and the fit stops with `missing value where TRUE/FALSE needed`. The failure reproduces on the package's own `wecan_sim` output, which fits at n = 200 (about 1,200 edges) and fails at every seed by n = 300 (about 2,500 edges). Of the variations tried at the failing size, only fitting the Normal to `log(weight)` runs. The others (`maxIterVB = 5`, `K = 4`, standardized weights, `p = 1`, and `"Poisson"`) all fail. Fitting to the logarithm is what Li and Sewell (2025) mean by assuming a log-normal distribution for non-noisy edges. The fitter itself implements only `Normal` and `Poisson`, so the transform is applied to the input, and `coverchecks.methods.wecan.wecan()` defaults to `log_weights=True`.

## Checking the installation

```sh
python3 -c "
import networkx as nx, random
from coverchecks.methods.wecan import wecan
rng = random.Random(0)
g = nx.DiGraph()
for b in range(3):
    for i in range(12):
        for j in range(12):
            if i != j:
                g.add_edge(b*12+i, b*12+j, weight=rng.lognormvariate(0, 0.4))
print(sorted(len(v) for v in wecan(g, weight='weight', max_clusters=10).values()))
"
```

The command prints the sizes of the communities that WECAN finds on three cliques of 12 nodes with log-normal weights. The build script runs the same check, and fails if no community comes back.

An unweighted graph raises `WecanDegenerateWeightsError` by design, because WECAN is a weighted model and constant weights give it nothing to fit.

## References

- Li, H. and Sewell, D. K. (2025). Model-based edge clustering for weighted networks with a noise component. Preprint.
- Pham, H. T. D. and Sewell, D. K. (2024). Automated detection of edge clusters via an overfitted mixture prior. *Network Science* 12(1), 88–106.
