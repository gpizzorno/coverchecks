# Scripts

This index lists every file in `scripts/` with the first line of its docstring or header comment. **Producer** marks a script registered in `coverchecks.report.sources.PRODUCERS` as the command writing a result file used by the papers, or run by a submission script registered there.

## Data Processing

| Filename | Description |
|---|---|
| `build_corpora.py` | Measure every corpus and write `runs/corpora.json` and `runs/planted_graphs.json`. **Producer.** |
| `build_dblp.py` | Build the DBLP co-authorship subsamples. |
| `build_enron.py` | Build a directed, timestamped correspondence network from the CMU Enron corpus. |
| `build_lfr.py` | Generate the directed LFR benchmark suite with planted overlapping communities. |
| `build_replicates.py` | Build further realizations of every planted suite, from each graph's own recorded parameters. |
| `build_sbm.py` | Generate the second planted family, a directed, degree-corrected block model with overlap. |
| `build_weight_samples.py` | Extract the edge-weight multisets of the real corpora, for planted suites with realistic weights. |
| `build_wikitopcats.py` | Build the wiki-topcats subsamples. |
| `fetch_suites.py` | Fetch the planted suites from the deposit on Zenodo into `data/`. |
| `record_wikitopcats_screen.py` | Replay the wiki-topcats subsample screen and record what it drew, kept, and discarded. **Producer.** |
| `repair_weighted_lfr_params.py` | Correct the recorded weight parameters of the stored weighted suite. |

## Third-Party Methods and Environments

| Filename | Description |
|---|---|
| `build_coda.sh` | Build CoDA, SNAP's library through this project's driver, into `coda/` in the tools folder, the location searched by `coverchecks/methods/coda.py`. |
| `build_graph_tool_env.sh` | Build graph-tool's Conda environment, for the DC-SBM control. |
| `build_linkcomm_rlib.sh` | Install the R package `linkcomm` (Kalinka and Tomancak 2011) into `rlib/` in the tools folder, as the reference for checking `coverchecks/methods/link_communities.py` (`tests/test_link_communities.py`). **Producer.** |
| `build_oslom.sh` | Fetch and build OSLOM 2.5 into `oslom2/` in the tools folder, the location searched by `coverchecks/methods/oslom.py`. |
| `build_wecan_rlib.sh` | Build WECAN's private R library, into `rlib/` in the tools folder. |
| `cd_dawn_rand_shim.cpp` | Replace `rand()` in CD-DAWN's reference binary, so that the binary and the reimplementation can be given the same sequence of draws (`validate_cd_dawn.py`). |
| `graph_tool_env.linux-64.txt` | The exact package list of the graph-tool environment on Linux, installed without solving by `build_graph_tool_env.sh`. |
| `make_latest_env.sh` | Build `.venv-latest`, the latest release of each graph library and graph-tool, beside the pinned `.venv`. **Producer.** |

## Validation of the Implementations

| Filename | Description |
|---|---|
| `check_link_communities.py` | Check `coverchecks.methods.link_communities` against the R package `linkcomm` on whole datasets. **Producer.** |
| `check_public_q_ov.py` | Check a public implementation of Nicosia et al.'s overlapping modularity against its definition. **Producer.** |
| `validate_cd_dawn.py` | Compare the CD-DAWN reimplementation with its authors' binary. |
| `validate_quality_measures.py` | Test whether the quality measures peak at the planted cover. **Producer.** |
| `validate_slpa_cdlib.py` | Score SLPA without its size-shaping stage beside cdlib's SLPA, on the wiki-topcats subsamples. **Producer.** |

## Cluster Campaigns

| Filename | Description |
|---|---|
| `make_battery_configs.py` | Emit harness sweep configs for the cluster campaigns. |
| `make_consensus_configs.py` | Emit the consensus-clustering sweep configs for the cluster. |
| `make_oslom_configs.py` | Emit OSLOM's sweep configs for the cluster, for the LFR grid and the wiki-topcats subsamples. |
| `make_realdata_jobs.py` | Emit the scripts for the real-data and timing campaigns. |
| `slurm/queue.sbatch` | Run a queue of sweeps and scripts as one job array. |
| `slurm/script.sbatch` | Run one script as a job. **Producer.** |
| `slurm/sweep.sbatch` | Run one sweep as a job array, a slice of its grid per task. |

## Results Processing

| Filename | Description |
|---|---|
| `aggregate.py` | Aggregate a set of wiki-topcats sweeps into summary and paired-comparison tables. |
| `analyse_consensus.py` | Compute cross-stream stability for the consensus sweep and report the trend in run count. **Producer.** |
| `analyse_oslom_sweep.py` | Analyse the OSLOM configuration sweeps in `runs/oslom_*`, and optionally write the record. **Producer.** |
| `analyse_realistic_battery.py` | Consolidate the reference-free diagnostics on the real-weight suite. **Producer.** |
| `analyse_stability_accuracy.py` | Collect stability, overlapping modularity, and accuracy for every setting of every planted sweep into one file. **Producer.** |
| `analyse_weight_map.py` | Consolidate the contrast and weights-only suites, which locate the point at which withholding the edge weights stops helping. **Producer.** |
| `analyse_weighted_battery.py` | Consolidate the reference-free diagnostics on the weighted suite, of known accuracy. **Producer.** |
| `analyse_weighted_methods.py` | Score SLPA, ego-splitting, and CD-DAWN with and without the graph's weights on the weighted planted suite. **Producer.** |
| `calibrate_sampled_omega.py` | Calibrate the sampled Omega estimator against the exact index on real covers. **Producer.** |
| `collect_timing_hosts.py` | Record the cluster node of every timed run, from the jobs' logs. **Producer.** |
| `compare_accuracy_measures.py` | Measure the loss of a partition index applied to an overlapping cover. **Producer.** |
| `compare_methods.py` | Score every method on a planted suite under one matched selection protocol. **Producer.** |
| `compare_wikitopcats.py` | Score OSLOM and SLPA on the wiki-topcats subsamples, and re-score OSLOM under a size floor. **Producer.** |
| `eval_baselines.py` | Score Leiden, ego-splitting, and CD-DAWN on a planted suite, for the method comparison. **Producer.** |
| `eval_collapse_methods.py` | Collapse any method's covers to one membership per node, on any planted suite. **Producer.** |
| `eval_collapse_rules.py` | Score seed-to-seed ARI under four collapse rules, beside Omega, on the retained covers. **Producer.** |
| `eval_compute_total.py` | Total the cluster compute from the scheduler's accounting table. **Producer.** |
| `eval_consensus_fallbacks.py` | Compare the consensus closing rules on the retained final ensembles. **Producer.** |
| `eval_consensus_weighting.py` | Test whether the consensus re-clustering needs the co-association weights. **Producer.** |
| `eval_cover_resolution.py` | Measure the share of each real graph resolved by the retained cover. **Producer.** |
| `eval_damping.py` | Find the quantity governed by the damping of Nicosia et al.'s null term. **Producer.** |
| `eval_dcsbm_overlap_blocks.py` | Record the DC-SBM's blocks for the planted overlapping nodes, on the main suite. **Producer.** |
| `eval_diagnostics.py` | Run the reference-free diagnostics on a registered dataset. **Producer.** |
| `eval_eq_ladders.py` | Run Shen et al.'s extended modularity (EQ) through the validation ladders beside overlapping modularity. **Producer.** |
| `eval_hub_conditioning.py` | Detect with the highest-degree nodes removed and then re-attached, on any dataset. **Producer.** |
| `eval_index_debris.py` | Measure the response of Omega and NMI_max to debris, holding the real disagreement fixed. **Producer.** |
| `eval_index_margin.py` | Measure OSLOM's margin over the partition baseline under all three accuracy indices. **Producer.** |
| `eval_lazar_ladders.py` | Run Lázár et al.'s overlapping modularity through the validation ladders. **Producer.** |
| `eval_logistic_ladders.py` | Run overlapping modularity's logistic belonging form through the validation ladders beside the product form. **Producer.** |
| `eval_mall_enron.py` | Run OSLOM on the Enron graph used by Mall et al. (2014), counting communities at every level. **Producer.** |
| `eval_margin_decomposition.py` | Decompose OSLOM's margin over the partition baseline by each node's planted membership count. **Producer.** |
| `eval_noise_draws.py` | Redraw the noise ladder of the validation protocol 30 times a level. **Producer.** |
| `eval_omega_terms.py` | Split Omega into its two terms on the method comparison's covers, and measure the planted covers' statistics. **Producer.** |
| `eval_overlap_recovery.py` | Score detected overlap against recovered overlap, for every method with retained covers. **Producer.** |
| `eval_pairing.py` | Measure the gain from pairing in a comparison of two configurations, on the wiki-topcats subsamples. **Producer.** |
| `eval_partition_ceiling.py` | Measure the partition ceiling of each planted graph, and OSLOM's covers collapsed to one membership. **Producer.** |
| `eval_qds_ladders.py` | Run Chen, Kuzmin, and Szymanski's overlapping modularity density through the validation ladders. **Producer.** |
| `eval_qlr_oracle.py` | Check LinkRank modularity (Q_lr) against a dense, independent oracle from Kim, Son, and Jeong's published equations. **Producer.** |
| `eval_reference_lfr_ladders.py` | Walk the validation ladders on LFR graphs from the authors' own generator. **Producer.** |
| `eval_timing.py` | Measure each method's wall-clock time on a size ladder, under one controlled protocol. **Producer.** |
| `eval_wecan.py` | Run WECAN on the weighted suite's first realization, to produce `runs/wlfr_wecan.json`. **Producer.** |
| `eval_weighted_baseline.py` | Score Leiden on the weighted suite, with and without the weights, as the baseline for the methods run both ways. **Producer.** |
| `eval_weighted_oslom.py` | Score OSLOM with the weights (`-w`) against OSLOM without them (`-uw`) on the weighted suite. **Producer.** |
| `eval_werw_replication.py` | Replicate De Meo et al.'s WERW-Kpath result for OSLOM under their own conditions. **Producer.** |
| `eval_werw_weights.py` | Measure the content of the WERW-Kpath weights: their contrast across planted communities, and their tie to degree. **Producer.** |
| `merge_diagnostic_fields.py` | Copy new fields from a diagnostic re-run into the recorded results. |
| `merge_hub_conditioning.py` | Gather the hub-removal configurations in `runs/c6/` into the record files. **Producer.** |
| `merge_real_weight_arms.py` | Gather the real-data configurations in the deposit's `runs/c3/` into the record files. **Producer.** |
| `resolution_limit.py` | Measure each quality measure's resolution limit on a ring of cliques. **Producer.** |
| `score_cddawn_arms_omega_exact.py` | Score Omega exactly, by moments, on the configurations in `runs/c19/`, and complete their rows. |
| `score_exact_accuracy.py` | Score Omega exactly on the 10,000-node and 50,000-node graphs, wherever the sweeps sampled it. |
| `score_weight_arms_omega_exact.py` | Score Omega exactly on the deposit's `runs/c3/` configurations that sampled it, and check the method on each enumerated one. **Producer.** |
| `survey_repositories.py` | Count the Netzschleuder networks that are directed, weighted, tagged with metadata, and of at least 1,000 nodes. **Producer.** |
| `sweep_dblp_granularity.py` | Sweep DBLP subsample granularity and test the null-term damping mechanism. **Producer.** |
