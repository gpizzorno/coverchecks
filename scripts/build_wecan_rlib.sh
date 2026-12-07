#!/usr/bin/env bash
# Build WECAN's private R library, into `rlib/` in the tools folder.
#
#   bash scripts/build_wecan_rlib.sh
#
# The library lives in the tools folder ($COVERCHECKS_TOOLS, else ~/.local/share/coverchecks,
# per user and machine): it survives reboots and temp cleaners, and this script remakes it from
# vendored sources in minutes on any machine. coverchecks/methods/wecan.py falls back to it when
# neither r_libs= nor $R_LIBS_USER is given, so no environment variable needs to outlive a shell.
#
# ---------------------------------------------------------------------------
# Source tarballs, in priority order (the build_oslom.sh pattern):
#   1. $WECAN_TARBALL / $ALSEC_TARBALL, if set
#   2. vendor/wecan/*.tar.gz  <- the vendored, commit-pinned copies, preferred
#   3. GitHub at the pinned commits, as a fallback
# See vendor/wecan/README.md for the commits and the SHA256s. CRAN dependencies install as current arm64 binaries
# (docs/wecan_setup.md explains why binaries), so the library is rebuildable, not
# bit-reproducible; MANIFEST.json records what each build actually installed.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOLS="${COVERCHECKS_TOOLS:-${XDG_DATA_HOME:-$HOME/.local/share}/coverchecks}"   # coverchecks/tools.py's tools_dir()
LIB="$TOOLS/rlib"
VENDOR="$PWD/vendor/wecan"
WECAN_COMMIT=8d9a3490531d3891d5b249256b3ca6282e5b09a8
ALSEC_COMMIT=d13d954d2c03aa88130ded81409aac0094688000
WECAN_SHA=7eabb9453820697892d2692a1ded878c403765dd02cfcf26a5d4b38fe2568c0a
ALSEC_SHA=f0f2293bff8986bf43b18c391f4f84d0767670bc764ecc26c3156e2badfb4d6b

command -v Rscript >/dev/null || { echo "Rscript not found. Install R first (docs/wecan_setup.md)"; exit 1; }

resolve() { # name, env override, pinned commit, repo, expected sha -> echoes a tarball path
  local name=$1 override=$2 commit=$3 repo=$4 sha=$5 path
  if [ -n "$override" ]; then path=$override
  elif compgen -G "$VENDOR/$name-*.tar.gz" >/dev/null; then path=$(compgen -G "$VENDOR/$name-*.tar.gz" | head -1)
  else
    path=$(mktemp -d)/$name-$commit.tar.gz
    echo "vendored $name tarball missing. Fetching $repo@$commit" >&2
    curl -sL -o "$path" "https://codeload.github.com/$repo/tar.gz/$commit"
  fi
  local got; got=$(shasum -a 256 "$path" | cut -d' ' -f1)
  if [ "$got" != "$sha" ]; then
    echo "warning: $name tarball SHA256 differs from the recorded one:" >&2
    echo "           got      $got" >&2
    echo "           recorded $sha" >&2
    echo "         A different tarball is a different experiment (vendor/wecan/README.md)." >&2
  fi
  echo "$path"
}

WECAN_TGZ=$(resolve WECAN "${WECAN_TARBALL:-}" "$WECAN_COMMIT" HaominLi7/WECAN "$WECAN_SHA")
ALSEC_TGZ=$(resolve aLSEC "${ALSEC_TARBALL:-}" "$ALSEC_COMMIT" hanhtdpham/aLSEC "$ALSEC_SHA")

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
tar -xzf "$WECAN_TGZ" -C "$WORK" && tar -xzf "$ALSEC_TGZ" -C "$WORK"
WECAN_DIR=$(find "$WORK" -maxdepth 1 -type d -name "WECAN-*" | head -1)
ALSEC_DIR=$(find "$WORK" -maxdepth 1 -type d -name "aLSEC-*" | head -1)

# local modifications, applied at build time. First (docs/wecan_setup.md, "Two Local Modifications"): WECAN pins
# MASS >= 7.3-61, which CRAN cannot satisfy on R 4.2.1; relax it by one patch level
sed -i '' 's/MASS (>= 7\.3-61)/MASS (>= 7.3-60)/' "$WECAN_DIR/DESCRIPTION"
# second: WECAN requests C++11, and RcppArmadillo 15's headers need C++14 or later (its
# compile fails with c++14-extension errors), so the requested standard is lifted to C++17
sed -i '' 's/C++11/C++17/g' "$WECAN_DIR/DESCRIPTION" || true
if [ -f "$WECAN_DIR/src/Makevars" ]; then sed -i '' 's/CXX11/CXX17/g' "$WECAN_DIR/src/Makevars"; fi

mkdir -p "$LIB"

# R's Makeconf hardwires FLIBS to CRAN's gfortran under /opt/R/arm64/gfortran (docs/wecan_setup.md, "Binary Packages First"),
# and aLSEC compiles from source, so its link needs a Fortran runtime. Where that tree is absent
# and a Homebrew gfortran exists, FLIBS is pointed at its runtime instead, through R_MAKEVARS_USER,
# touching nothing outside this build
MAKEVARS=""
if [ ! -d /opt/R/arm64/gfortran ] && command -v gfortran >/dev/null; then
  GFORT_DIR=$(cd "$(dirname "$(gfortran -print-file-name=libgfortran.dylib)")" && pwd)
  EMUTLS_DIR=$(cd "$(dirname "$(gfortran -print-file-name=libemutls_w.a)")" && pwd)
  MAKEVARS="$WORK/Makevars"
  GFORT_BIN=$(command -v gfortran)
  {
    # makeconf hardwires both the runtime (FLIBS) and the compiler (FC/F77) into the absent
    # CRAN tree; igraph's vendored ARPACK is Fortran source, so the compiler is needed too
    printf 'FC = %s\n' "$GFORT_BIN"
    printf 'F77 = %s\n' "$GFORT_BIN"
    printf 'FLIBS = -L%s -L%s -lgfortran -lquadmath -lemutls_w\n' "$GFORT_DIR" "$EMUTLS_DIR"
  } > "$MAKEVARS"
  echo "CRAN gfortran tree absent. FC/FLIBS -> Homebrew gfortran ($GFORT_BIN)"
fi

echo "installing into $LIB"
env WECAN_LIB="$LIB" WECAN_SRC="$WECAN_DIR" ALSEC_SRC="$ALSEC_DIR" \
    ${MAKEVARS:+R_MAKEVARS_USER="$MAKEVARS"} Rscript --vanilla - <<'RS'
lib <- Sys.getenv('WECAN_LIB'); .libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = 'https://cloud.r-project.org'))
# binaries, not source: CRAN's arm64 R expects gfortran under /opt/R/arm64, and aricode needs
# C++17—docs/wecan_setup.md, "Binary Packages First", records both walls
binary <- c('Rcpp', 'RcppArmadillo', 'igraph', 'mclust', 'aricode', 'dplyr',
            'LaplacesDemon', 'MASS', 'mvtnorm', 'movMF', 'rARPACK', 'remotes',
            # undeclared, but imported by WECAN's and aLSEC's NAMESPACE files, so needed to load WECAN
            # (docs/wecan_setup.md, "Three Undeclared Dependencies")
            'label.switching', 'MCMCpack', 'truncnorm')
# `requireNamespace` alone is the wrong guard: MASS ships with R itself at 7.3-57, below the
# 7.3-60 WECAN's (relaxed) pin needs. And CRAN's binary shelf for a retired R is frozen at
# retirement-era versions (RcppArmadillo 0.12.8 against a pin of 14.2.3.1), so binaries alone
# cannot satisfy the pins either. The guard below is version-aware, tries the binary first, and
# falls back to source where the binary is still too old; the FLIBS Makevars written above is
# what makes those source builds link
minimum <- c(Rcpp = '1.0.0', RcppArmadillo = '14.2.3.1', igraph = '2.1.4', mclust = '6.1.1',
             aricode = '1.0.3', dplyr = '1.1.4', LaplacesDemon = '16.1.6', MASS = '7.3-60')
# versions are read from disk, never through requireNamespace/packageVersion: those prefer a
# namespace once it is loaded, and the first check of a package loads it, so a later check
# would keep reporting the stale version after a successful reinstall
satisfied <- function(p) {
  path <- find.package(p, quiet = TRUE)
  if (length(path) == 0) return(FALSE)
  if (!p %in% names(minimum)) return(TRUE)
  version <- package_version(read.dcf(file.path(path[1], 'DESCRIPTION'), fields = 'Version')[1])
  version >= minimum[[p]]
}
for (p in binary) {
  if (!satisfied(p)) install.packages(p, lib = lib, type = 'binary')
  if (!satisfied(p)) install.packages(p, lib = lib, type = 'source')
  if (!satisfied(p)) stop('could not satisfy ', p, ' >= ', minimum[[p]])
}
if (!requireNamespace('aLSEC', quietly = TRUE)) {
  remotes::install_local(Sys.getenv('ALSEC_SRC'), lib = lib, upgrade = 'never')
}
if (!requireNamespace('WECAN', quietly = TRUE)) {
  remotes::install_local(Sys.getenv('WECAN_SRC'), lib = lib, upgrade = 'never')
}
RS

# what this build installed, beside the library it installed into
WECAN_LIB="$LIB" Rscript --vanilla - <<'RS' > "$WORK/versions.txt"
lib <- Sys.getenv('WECAN_LIB'); .libPaths(c(lib, .libPaths()))
pkgs <- c('WECAN', 'aLSEC', 'Rcpp', 'RcppArmadillo', 'igraph', 'mclust', 'aricode', 'dplyr',
          'LaplacesDemon', 'MASS', 'mvtnorm', 'movMF', 'rARPACK', 'remotes',
          'label.switching', 'MCMCpack', 'truncnorm')
for (p in pkgs) cat(p, as.character(packageVersion(p)), '\n')
cat('R', paste(R.version$major, R.version$minor, sep = '.'), '\n')
cat('platform', R.version$platform, '\n')
RS
LIB="$LIB" VERSIONS="$WORK/versions.txt" WECAN_TGZ="$WECAN_TGZ" ALSEC_TGZ="$ALSEC_TGZ" \
WECAN_SHA="$WECAN_SHA" ALSEC_SHA="$ALSEC_SHA" .venv/bin/python - <<'PY'
import json, os, time
packages = {}
meta = {}
for line in open(os.environ['VERSIONS']):
    name, value = line.split()[0], line.split()[1]
    (meta if name in ('R', 'platform') else packages)[name] = value
manifest = {
    'built': time.strftime('%Y-%m-%d %H:%M'),
    'r': meta.get('R'), 'platform': meta.get('platform'),
    'sources': {os.path.basename(os.environ['WECAN_TGZ']): os.environ['WECAN_SHA'],
                os.path.basename(os.environ['ALSEC_TGZ']): os.environ['ALSEC_SHA']},
    'packages': packages,
}
path = os.path.join(os.environ['LIB'], 'MANIFEST.json')
open(path, 'w').write(json.dumps(manifest, indent=1) + '\n')
print('wrote', path)
PY

# the install check from docs/wecan_setup.md, through the wrapper's own default-path resolution
echo "smoke test: three 12-cliques through coverchecks.methods.wecan ..."
.venv/bin/python - <<'PY'
import networkx as nx, random
from coverchecks.methods.wecan import wecan
rng = random.Random(0)
g = nx.DiGraph()
for b in range(3):
    for i in range(12):
        for j in range(12):
            if i != j:
                g.add_edge(b * 12 + i, b * 12 + j, weight=rng.lognormvariate(0, 0.4))
sizes = sorted(len(v) for v in wecan(g, weight='weight', max_clusters=10).values())
print('community sizes:', sizes)
assert sizes, 'no communities came back'
PY
echo "OK: $LIB is ready"
