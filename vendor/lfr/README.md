# The Reference LFR Generator (Directed, Overlapping)

Every planted directed LFR graph in this project comes from `coverchecks/benchmarks/lfr.py`, a reimplementation written so that direction, edge weights, and planted overlap could be combined in one generator. `scripts/eval_reference_lfr_ladders.py` checks the results of the papers on the quality measures with graphs from the authors' own generator instead: it builds this package, generates the 36 configurations of the main suite with it, and walks the validation ladders on them.

| | |
|---|---|
| file | `directed_networks.tar.gz` |
| size | 27,203 bytes |
| SHA256 | `0902da6fe9aafd3b7077eb6e678cbb2fa41142a6dab1bed44ce805418e68be0a` |
| retrieved | 2026-11-11, from [Andrea Lancichinetti's Google Drive](https://drive.usercontent.google.com/download?id=1VdhFeZvNwtMl8i08TGj8OslAIXzyBYGK&export=download&authuser=0) |
| also at | <https://github.com/andrealancichinetti/LFRbenchmarks> (not compared with this archive) |
| package | "directed unweighted networks with overlapping nodes", ReadMe dated 21 August 2009 |
| licence | GPL (the archive carries `gpl.txt`) |

It implements Lancichinetti and Fortunato, "Benchmarks for testing community detection algorithms on directed and weighted graphs with overlapping communities" (2009).

`scripts/eval_reference_lfr_ladders.py` builds it itself, into `lfr_reference/` in the tools folder, with the package's own `make` (one `g++ -O3` line). The binary reads its random seed from `time_seed.dat` in the working directory and increments it after each run, so the script writes that file before every graph.
