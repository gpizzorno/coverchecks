#!/usr/bin/env Rscript
# Driver for coverchecks/methods/wecan.py. Reads a tab-separated "source target weight" edge list with
# 1-based integer node ids, runs WECAN, and writes the per-edge cluster assignment as JSON
# in the same order the edges were read.
suppressMessages({
  lib <- Sys.getenv("R_LIBS_USER")
  if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
  library(WECAN); library(igraph)
})

args <- commandArgs(trailingOnly = TRUE)
edge_file <- args[1]; out_file <- args[2]
K <- as.integer(args[3]); p <- as.integer(args[4])
noise_mean <- as.numeric(args[5]); distribution <- args[6]
max_iter <- as.integer(args[7]); max_iter_vb <- as.integer(args[8])
seed <- as.integer(args[9])

set.seed(seed)
el <- utils::read.table(edge_file, sep = "\t", col.names = c("from", "to", "weight"))
n <- max(el$from, el$to)
g <- igraph::make_empty_graph(n = n, directed = TRUE)
g <- igraph::add_edges(g, rbind(el$from, el$to))
igraph::E(g)$weight <- el$weight

fit <- WECAN::wecan(g, K = K, p = p, noise_mean = noise_mean,
                    distribution = distribution,
                    maxIter = max_iter, maxIterVB = max_iter_vb)

z <- as.integer(fit$estimates$Z_est)
stopifnot(length(z) == nrow(el))
writeLines(sprintf('{"clusters": [%s], "n_clusters": %d}',
                   paste(z, collapse = ","), length(unique(z))), out_file)
