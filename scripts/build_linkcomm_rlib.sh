#!/usr/bin/env bash
# Install the R package `linkcomm` (Kalinka and Tomancak 2011) into `rlib/` in the tools folder, as the reference that
# `coverchecks/methods/link_communities.py` is checked against (`tests/test_link_communities.py`).
#
#   bash scripts/build_linkcomm_rlib.sh
#
# The package is only a reference here: the comparison runs coverchecks/methods/link_communities.py, because the package's
# clustering cannot reach the suites at 10,000 nodes and above (see that module's docstring). It is
# therefore built on the machine that runs the reference test, not on the cluster.
#
# Source tarball, in priority order (the build_wecan_rlib.sh pattern):
#   1. $LINKCOMM_TARBALL, if set
#   2. vendor/linkcomm/linkcomm-*.tar.gz  <- the vendored, commit-pinned copy, preferred
#   3. GitHub at the pinned commit, as a fallback
# linkcomm was archived on CRAN on 2025-07-10; the GitHub repository carries 1.0-15 (2025-06-22),
# the version vendored. Its CRAN dependencies install as binaries where they are missing, and
# rlib/LINKCOMM_MANIFEST.json records what was installed.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOLS="${COVERCHECKS_TOOLS:-${XDG_DATA_HOME:-$HOME/.local/share}/coverchecks}"   # coverchecks/tools.py's tools_dir()
LIB="$TOOLS/rlib"
VENDOR="$PWD/vendor/linkcomm"
COMMIT=8ab2ff109ec752f80e4b308fbf84f1a3a1ebf8eb
SHA=261364f55d99d35ab3332228dde0d3aacb7ce1ac52148613d3e0cf3705bb9f89

command -v Rscript >/dev/null || { echo "Rscript not found; install R first"; exit 1; }

if [ -n "${LINKCOMM_TARBALL:-}" ]; then TGZ=$LINKCOMM_TARBALL
elif compgen -G "$VENDOR/linkcomm-*.tar.gz" >/dev/null; then TGZ=$(compgen -G "$VENDOR/linkcomm-*.tar.gz" | head -1)
else
  TGZ=$(mktemp -d)/linkcomm-$COMMIT.tar.gz
  echo "vendored linkcomm tarball missing; fetching alextkalinka/linkcomm@$COMMIT" >&2
  curl -sL -o "$TGZ" "https://codeload.github.com/alextkalinka/linkcomm/tar.gz/$COMMIT"
fi
GOT=$(shasum -a 256 "$TGZ" | cut -d' ' -f1)
if [ "$GOT" != "$SHA" ]; then
  echo "⚠️  linkcomm tarball SHA256 differs from the recorded one: got $GOT, recorded $SHA" >&2
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
tar -xzf "$TGZ" -C "$WORK"
SRC=$(find "$WORK" -maxdepth 1 -type d -name "linkcomm-*" | head -1)
mkdir -p "$LIB"

echo "installing linkcomm into $LIB"
env LINKCOMM_LIB="$LIB" LINKCOMM_SRC="$SRC" LINKCOMM_COMMIT="$COMMIT" LINKCOMM_SHA="$GOT" Rscript --vanilla - <<'RS'
lib <- Sys.getenv('LINKCOMM_LIB'); .libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = 'https://cloud.r-project.org'))
for (p in c('igraph', 'RColorBrewer', 'dynamicTreeCut')) {
  if (length(find.package(p, lib.loc = .libPaths(), quiet = TRUE)) == 0) {
    install.packages(p, lib = lib, type = 'binary')
  }
}
install.packages(Sys.getenv('LINKCOMM_SRC'), lib = lib, repos = NULL, type = 'source')
suppressMessages(library(linkcomm, lib.loc = lib))
versions <- sapply(c('linkcomm', 'igraph', 'RColorBrewer', 'dynamicTreeCut'),
                   function(p) as.character(packageVersion(p, lib.loc = .libPaths())))
manifest <- c(sprintf('  "%s": "%s"', names(versions), versions),
              sprintf('  "commit": "%s"', Sys.getenv('LINKCOMM_COMMIT')),
              sprintf('  "tarball_sha256": "%s"', Sys.getenv('LINKCOMM_SHA')),
              sprintf('  "R": "%s"', R.version.string))
writeLines(c('{', paste(manifest, collapse = ',\n'), '}'), file.path(lib, 'LINKCOMM_MANIFEST.json'))
cat('linkcomm', versions[['linkcomm']], 'installed\n')
RS
