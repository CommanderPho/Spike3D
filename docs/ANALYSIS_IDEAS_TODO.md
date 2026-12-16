# Analysis ideas TODO tree

Extracted 2026-12-16 (Pacific) from comments in this repo: `#` comments, analysis docstrings, and notebook markdown that states an analysis. Duplicate session notebooks are cited once. A box is checked when the surrounding code carries the analysis out, or the comment itself is marked `[x]` / `[X]`. An open box is a suggestion, an unchecked `- [ ]`, or a step the comment still calls unfinished.

`pyPhoPlaceCellAnalysis` is not in this checkout. Ideas that live only in that package are absent here unless a Spike3D comment states them.

## Place fields and tuning

- [x] Build four directional templates (long/short by LR/RL) from directional place fields.
  - Source: `PendingNotebookCode.py` section `2023-10-26 - Directional Placefields to generate four templates`.
- [x] Plot those templates (sorted pf1D heatmaps and odd/even long/short peak-rank stacks) while debugging them.
  - Source: `PendingNotebookCode.py` section `2023-10-31 - Debug Plotting for Directional Placefield Templates`.
- [x] Sweep place-field parameters. `_compute_parameter_sweep` builds a PfND for each `(smooth, grid_bin)` pair. The commented example grid is smooth `(None, 0.5, 1, 2, 5)` and grid bin `(1,1), (5,5), (10,10)`.
  - Source: `PendingNotebookCode.py` section `2023-03-09 - Parameter Sweeping`.
- [x] Swap plot x and y the way Kamran suggested.
  - Source: `PendingNotebookCode.py` `2023-07-13`.
- [x] Jonathan firing-rate analyses, and batch export of firing-rate figures.
  - Source: `scripts/iPython_Analysis.ipy` `2022-10-26` and `2022-11-05`.
- [x] Trial-by-trial activity as its own result.
  - Source: `EXTERNAL/DEVELOPER_NOTES/DocumentationNotebooks/2024-05-29-Dill Picking Errors with simple ComputationResult classes.ipynb` section `2024-05-28 - TrialByTrialActivity`.
- [x] Test whether a cell is responsive with 50 random resamples. If the result sits near 0.05, increase the resample count.
  - Source: `EXTERNAL/TESTING/OLD/2021-12-11-PhoPy3DKamranPositionAnalysis.ipynb`.
- [ ] Use place-field value as the Z height of a 3D display, unwrapping (for example `.ravel()`) so the field can be drawn in space.
  - Source: `EXTERNAL/DEVELOPER_NOTES/DOCUMENTATION.py`.
- [ ] Get place-field results for an arbitrary time range from plain dataframes instead of a full recompute.
  - Source: `SCRATCH/NeuropyPipeline_Visualizations.ipynb` (“Idea: use simple dataframes…”).
- [ ] Recompute the raw spike-count tuning maps and check that spikes actually land in the high-count bins. Overlay the 2D map and the spikes as the check.
  - Source: `EXTERNAL/TESTING/OLD/2021-12-30-PhoPy3DCommonPipeline.ipynb`.
- [ ] `frate_thresh=0.0` yields zero good place-field neurons for every computation. The comment flags that as a bug in the threshold.
  - Source: same notebook, `PlacefieldComputationParameters(..., frate_thresh=0.1)`.
- [ ] The open-field firing-rate filter at 5.0 Hz looks too high. The comment suggests trying about 1.0 Hz.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatS_D1OpenField.ipynb`.
- [ ] Allow the generic result builder to override `qclu` and inclusion firing rate, the way the other user function does.
  - Source: `ReviewOfWork_2026-04-01.ipynb` `2025-03-11`.
- [ ] Document the classes in `DirectionalPlacefieldGlobalComputationFunction.py`.
  - Source: `EXTERNAL/DEVELOPER_NOTES/DOCUMENTATION.py` `2025-03-04`.

### Theta-phase place fields

- [ ] Build a separate place field for each theta-phase bin.
  - Source: `EXTERNAL/TESTING/testing_notebooks/PhoNatThetaDetectionTesting.ipynb`, markdown “Future: theta-dependent placefields”.
  - [ ] One phase set should be the animal representing the present, and that set should predict location. The comment leaves “the rest of the variability” open.
  - [ ] Start from a Hilbert transform.
  - [ ] At higher running speeds theta is sawtooth. Split peak-to-trough from trough-to-peak.
  - [ ] Remember Eloy’s theta-dependent place fields (Nat was going to send a reference).

### In-field rate, and how a spike should vote

- [ ] Compute in-field and out-of-field bins and centroids, their expected firing rates, and reliability (false-positive and false-negative spike rate). A later cell in the same notebook is labeled “Working part”.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` markdown `2026-06-19`.
  - [ ] Score a cell’s activity in each time bin by its firing rate, or by the change in firing rate, against the expected in-field versus out-of-field change.
  - [ ] Rate should point at a set of bins characteristic of that change, not at “any bin inside the field”.
  - [ ] A cell firing at 1 Hz when its in-field rate is 10 Hz and its out-of-field rate is 0.01 Hz should vote for a band partway down from the peak, with some slack. The peak itself should not be the most likely place.
  - [ ] More spikes should not make that vote harder. Extra spikes can mean a different place, closer to the peak, inside the same field.
  - [ ] The comment asks whether the decoder already does this, and answers that it does not.

## Position bins and track geometry

- [x] Standardize position bins between the short and long tracks.
  - Source: `PendingNotebookCode.py` section `2022-12-18 - Added Standardization of Position bins between short and long`.
- [x] Post-hoc, force laps and the long/short bins into conformance.
  - Source: `PendingNotebookCode.py` section `2023-05-16 - Manual Post-hoc Conformance for Laps and Long/Short Bins`.
- [x] Global and long tuning curves for the shared cells must share a bin count. That assert is live.
  - Source: `PendingNotebookCode.py` inside the conformance helper (`global and long should have the same bins`).
- [ ] Short and long tuning curves should share a bin count too. That assert is commented out.
  - Source: same function (`short and long should have the same bins`).
- [ ] Take the position binning from `compute_short_long_constrained_decoders` so it follows the long track automatically.
  - Source: `InteractivePipelineLoadFromPickle.ipynb` `2023-05-16`. Same note is copied into the Bapun and open-field loaders.
- [ ] Set each config’s `computation_epochs` from the current laps object.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` `2023-05-16`.
- [ ] Finish `refined_grid_bin_bounds` (the assignment is still commented).
  - Source: `PendingNotebookCode.py` `2023-05-16`.
- [ ] Open-field grid bounds should come from the decoder’s `xbin` / `ybin` ends, not from a hardcoded box.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb`.
- [x] Drop `vvp01` / `one` / `2006-4-10_12-25-50`. `x` and `lin_pos` are shifted, and the shift shows up on place-field peaks.
  - Source: `ProcessBatchOutputs_qclus1246789_Only.ipy` and the same note in `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [x] Drop `vvp01` / `two` / `2006-4-10_12-58-3`. The context decoder calls almost all non-lap pre-delta time “short”, and the session has few replays.
  - Source: `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [ ] A two-valued y-band (no middle) is a weaker claim than reading the upper versus lower decoded bins directly.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatK_D4OpenField.ipynb` `2026-02-19`.
- [ ] On the W-track, compare the decoded time binning with the maze plotter’s time base (median Δt).
  - Source: `SingleDayWTrackLearning/InteractivePipelineLoadFromPickle_DANDI_SingleDayWTrackLearning_sub-JDS-SingleDay-JS15.ipynb`.
- [ ] On the same view, compare the decoded peak (most likely position) with measured position, and report how peaked the posterior is (`max`, `mean`, and a simple entropy).
  - Source: same notebook.

### Image moments as a shape descriptor

- [x] Image moments, checked against OpenCV: raw moments, central moments (translation invariant), scale invariants, Hu moments (rotation invariant).
  - Source: `SCRATCH/Image_Moments.ipynb`.
  - [x] Use them for blob detection, centroids, intensity orientation, and contour matching.
  - [ ] The notebook points at matching rotation and translation in brain images as an application. It does not wire that to place fields or posteriors.

## Bayesian decoding and posteriors

- [x] Keep the flat Poisson term explicit: `P(x) * exp(-tau * sum(F))` over position bins.
  - Source: `SCRATCH/bayesian_decoder_prob_calc_version_testing.py` (“Flat common term”).
- [x] Interactive 2D decode with tunable spike counts, as a way to see the decoder equation.
  - Source: `ReviewOfWork_2026-04-01.ipynb` `2026-07-17 - Bayesian Decoder Eqn Intuition`.
- [x] Marginals over the decoded posterior.
  - Source: `PendingNotebookCode.py` section `2024-01-19 - Marginals`. Ripple and lap marginal tables are what the later export comments write (`ripple_marginals_df`, `laps_marginals_df`, and the per-time-bin versions).
- [x] Posterior confidence: for each time bin, the maximum of the posterior over position, as a rough certainty. Computed for long-decoding-of-short-epochs and short-decoding-of-long-epochs.
  - Source: `PendingNotebookCode.py` `_compute_epoch_posterior_confidences`, section `2022-12-22 - Posterior Confidences/Certainties`.
- [ ] Normalize a position marginal like a PDF. The comment tries dividing by the number of time bins, then divides by the nansum instead, and still asks which normalization is right.
  - Source: `ReviewOfWork_2026-04-01.ipynb`.
- [x] Stack the three curves used inside one epoch as a diagnostic plot.
  - Source: `PendingNotebookCode.py` `2023-04-17`.
- [ ] `filtered_spikes_df` copied off the one-step decoder is only the first epoch. The comment says that is the wrong spike source for a multi-epoch result.
  - Source: `InteractivePipelineLoadFromPickle.ipynb`.
- [ ] Directional lap epochs are named `maze1_any` while `sess.epochs` labels the same interval `maze1`. Slicing has to strip `_any`.
  - Source: `ReviewOfWork_2026-04-01.ipynb` `2023-11-10`.
- [ ] For each PBE, pick the decoder track that belongs to that epoch, and the datasource that belongs to that epoch. The comment says the current loop needs to walk the active decoder names.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` `2026-02-16`.
- [ ] `epoch_t_bin_high_prob_masks_dict` or `epoch_high_prob_masks_dict` should update the final decoded masks.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatK_D4OpenField.ipynb` `2026-01-21`.
- [ ] A nearest-time lookup can return an index whose time is later than the query time. The comment flags that as a correctness bug in the decoded-position callback.
  - Source: `PendingNotebookCode.py` near `_update_nearest_decoded_most_likely_position_callback`.

### Which epochs get decoded

- [x] Train on laps, on PBEs, or on non-PBE epochs, and decode laps, PBEs, non-PBE, or the continuous session. The review notebook’s context grid is those combinations, mostly on a 1D pseudo-2D decoder.
  - Source: `ReviewOfWork_2026-04-01.ipynb` (`trained_compute_epochs` in `{'laps','pbe','non_pbe'}`, `known_named_decoding_epochs_type`).
- [x] Add continuous decoded results under `known_named_decoding_epochs_type='continuous'`.
  - Source: same notebook, “Phase 2.5”.
- [x] Add the non-PBE decoders onto the `.decoders` dict.
  - Source: same notebook, “Phase 2.55”, and the `2025-02-20` note for `nonPBE_results._build_merged_joint_placefields_and_decode`.
- [x] Build masked per-time-bin spike variants, then fold those per-time-bin results back to per-epoch results.
  - Source: same notebook, “Phase 3” and “Phase 5”.
- [x] Pull the compute epochs from the context. Marked done in the comment (`[X]`, `2025-03-11`).
  - Source: same notebook.
- [ ] A 2D pseudo-2D search context is written next to the 1D one and left commented. The 1D query is what runs.
  - Source: same notebook (`pfND_ndim=2` search context).

### Time-bin size

- [x] Bin-by-bin decode performance on all laps, repeated across time-bin sizes.
  - Source: `ReviewOfWork_2026-04-01.ipynb` banner “Computes bin-by-bin performance analysis for all laps” / “Multiple time-bin-sizes”.
- [x] The same bin-by-bin performance on the held-out laps only.
  - Source: same notebook, “just the test (as opposed to the train) laps”.
- [x] Figure S3 is the effect of time-bin duration on decoding performance. The archive notebook’s export path is that figure.
  - Source: `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [ ] Re-export `(decoded_posteriors).h5` with pseudo-2D stored under the decoder key `pseudo2D`.
  - Source: `ProcessBatchOutputs_qclus1246789_Only.ipy` `2026-11-18`.

## Replay scores

### Heuristic trajectory scores

- [x] Score decoded replay with the heuristic family: longest sequence length and its ratio, direction-change ratio, congruent-direction ratio, total variation, integral of the second derivative, stddev of the first difference, and jump velocity. The notebook sorts epochs by `longest_sequence_length_ratio`.
  - Source: `SCRATCH/2024-08-01 - Heuristic Analysis.ipynb` (the sort key, with `longest_sequence_length` left as a commented alternative).
  - [ ] Sort by raw `longest_sequence_length` instead of the ratio. That line is commented beside the ratio.
- [x] Figure S7 is the demonstration of those heuristics for trajectory-like replay. Figure S8 and S9 are the same `P_Short` scatter after heuristic filtering, per time bin and per epoch.
  - Source: export-path comments in `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [x] An epoch is kept or dropped with an `is_valid_epoch` column, and epochs are filtered by the heuristic criteria.
  - Source: `SCRATCH/2024-09-05 - Across Session_GL.ipynb` `2024-03-14`, and `ReviewOfWork_2026-04-01.ipynb` `2024-03-04`.
- [ ] Participation and duration histograms split by `passes_heuristic` should show no difference. Also ask whether the number of bins in an event correlates with `abs(per-epoch P_Short)`.
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb` markdown `2025-04-17 - TODO Histograms Matrices`.
- [ ] For scatter F8, call an event significant from the best decoder for that event (the most likely one), rather than from a fixed decoder.
  - Source: same notebook, comment beside the shuffle question.
- [ ] Radon fit: reconstruct the detected line from intercept and velocity alone.
  - Source: `SCRATCH/2024-04-20 - silx_RadonTransformTesting.ipynb`.
- [ ] Run that Radon path on the `long_LR` decoder specifically. The comment is an open checkbox.
  - Source: same notebook `2026-10-07`.

### Weighted correlation

- [x] Per-epoch weighted correlation of the decoded posterior, Pearson and Spearman, separately for the long decoder and the short decoder.
  - Source: `PendingNotebookCode.py` section `2023-10-19 Weighted Correlation`. Docstring on `compute_epoch_weighted_correlation`: weighted correlation for the epoch given the decoded posterior, with `X` and `Y` flattened and `W` the posterior matrix.
- [x] Weighted-correlation shuffles are an exported table (`ripple_WCorrShuffle_df`) and a notebook section (“Shuffles”, `2026-10-08`).
  - Source: `SCRATCH/2024-04-20 - silx_RadonTransformTesting.ipynb`.
  - [x] Null hypothesis written on that shuffle: under a cell-ID shuffle of the track templates, short events (few bins) get a higher absolute weighted correlation than long events.
- [x] Weighted correlation stays high on every piece of a real sweep, and it drops when the epoch also contains the flat bins on either side of the sweep.
  - Source: `SCRATCH/2026-10-01 - WeightedCorrelation Shortcomings Analysis.ipynb` (figure title in the cell).
- [ ] Add weighted correlation to the across-session plots if a dataframe for it exists and has been computed.
  - Source: `SCRATCH/2024-09-05 - Across Session_GL.ipynb` `2024-03-02`. The same checkbox is copied through the other `SCRATCH/2024-* - Across Session*.ipynb` files and `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024.md`.

### Rank order of spikes inside an epoch

- [x] Give up the first rank-order comparison across replays. The comment says the replay sample sizes made them uncomparable, and that this was what convinced Kamran. Dated `2022-02-17` in the banner (the year sits next to later 2022-12 sections).
  - Source: `PendingNotebookCode.py` section `Giving up on Rank-Order Sequence Analysis`.
- [x] Replace that with a weighted center-of-mass firing order: first spike (or median spike) of each cell inside the epoch, then dense rank. Spearman correlation of cell id versus that rank.
  - Source: `PendingNotebookCode.py` `SpikesRankOrder`, comment `2023-02-16`.
  - [x] The scipy warning quoted in the docstring: the Spearman p-value is only accurate for very large samples (more than about 500). Replay epochs are smaller than that.
  - [ ] Replace the asymptotic p-value with a permutation test (`permutation_type='pairings'`). The call is commented, and the one left live raises `ValueError` because a sample has fewer than two observations.
    - Source: same class, `2023-02-16 TODO`.
- [ ] Keep the indices actually used for a template and epoch. The rank-order raster debugger needs them.
  - Source: `SCRATCH/2023-12-08 - InteractiveRasterPlotter.ipynb` `2023-11-22`.
- [ ] Shuffle unit ids across all four templates (pseudo-2D decode, then split back to 1D). The comment notes that some decoders that currently have enough active cells would then fall under the minimum.
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.

### Clear replays are ambiguous between tracks

- [ ] A replay that is a clean diagonal in the posterior is ambiguous: the long and short decoders barely differ on it.
  - Source: `SCRATCH/2024-09-05 - Across Session_GL.ipynb` (`IDEA`, “by definiition ambiguous”). Same sentence in the other across-session notebooks and in `PhoDibaPaper2024.md`.

### Spatial subsequences (v1 and v2)

- [x] Compare v1 and v2 spatial-subsequence tables from the same PBE-concat batch: `(spatial_subsequences_df)` versus `(spatial_subsequences_v2_df)`.
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb` `2026-12-10`.
- [x] Heuristic exports the notebook treats as v2 (it calls them the non-legacy `SubsequencesPartitioningResult`, default since 2026-12-10 18:00) have no version in the filename. The comment says to exclude exports dated on or before that switch.
  - Source: same notebook.
- [x] Preplay-like bins: `pre_post_delta_category == 'pre-delta'` and `P_Short > 0.9`. The comment says that check was added; the checkbox next to it was left open.
  - Source: same notebook `2026-09-18` (`is_preplay_like`).
- [x] Teach the v2 steps on a synthetic decoder trace with the default parameters.
  - Source: `docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_figures.py` sections “Synthetic epochs”, “v2 step-by-step”.
- [x] Per-run metrics and evidence on a Gaussian posterior whose width changes the position-likeness score. A NaN column is uniform. Bin 7 is a one-bin blip.
  - Source: same file, “Per-run metrics and evidence”.
- [x] A redundancy flag on a run feeds the downstream phenotypes and RE classes.
  - Source: same file, “Redundancy flag -> downstream phenotypes / RE classes”.
- [x] Population benchmark of v1, v2 defaults, and v2 with one extra gate. `min_duration_s` is off by default; the `v2_dur` variant turns it on at 0.1 s to show what that gate trades away.
  - Source: `docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_population_benchmark.py`.

## Surprise and relative entropy

- [x] Long-versus-short expected surprise.
  - Source: `PendingNotebookCode.py` section `2023-04-10 - Long short expected surprise`.
- [x] A null place field for that surprise: circularly rotate the 1D field (`_scramble_curve`, default roll 10 bins).
  - Source: same section.
- [x] Relative entropy of an iterative `pf_1D_dt`, so a lap or an intra-lap period has a surprise. The 2022-12-09 comment says this was almost working; later banners say the surprise pass was being finished and recomputed in batch.
  - Source: `EXTERNAL/TESTING/testing_notebooks/BatchGenerateOutupts-2022-12-15.ipynb` `2022-12-09`; `PendingNotebookCode.py` sections `2022-12-15 Finishing Up Surprise` and `2022-12-14 Batch Surprise Recomputation`.
- [x] Surprise shuffling.
  - Source: `SCRATCH/2023-11-15_BatchNotebookExport.py` `2023-10-11 - Surprise Shuffling`.
- [ ] `_normalize_flat_relative_entropy_infs` is marked WIP (2022-12-14). The docstring says to replace infinite relative entropy with a finite maximum before min-max scaling to `(-1, 1)`. The body zeros the infs, and the line that would restore them is commented out.
  - Source: `PendingNotebookCode.py`.

## Position transition matrix

- [x] First-order transition matrix of occupied position bins on `maze1` (64 states in the note).
  - Source: `SCRATCH/TransitionMatrixAnalysis.py` `2023-03-08 - Build Transition Matrix for each position bin`.
- [x] Second- and third-order structure from powers of that matrix (`matrix_power` 2 and 3). A direct `transition_matrix(..., markov_order=2 or 3)` call is commented beside that.
- [ ] The commented viewer also wanted a place-field overlap-density matrix next to the transition matrix (`pf_overlapDensity_2D`).

## Long and short cell classes, and what replays contain

### How a long-dominant cell is defined

The archive notebook argues with itself in comments. Later lines replace earlier ones.

- [x] First definition, then rejected in the same comment: long-dominant means a place field on the long track, stable on long, unstable on short, and ideally no place field on short. The comment then says to drop the place-field requirement entirely (`2025-08-01`).
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [x] Relaxed rule: no contra-track activity. The comment says it looks better and is not significant (`2025-08-06`).
- [x] Relaxed further: no contra activity among participating cells, plus stability in the dominant period. Kamran’s note in the comment: the laps plot does not show clear dominance, and many cells do not change.
- [x] `dominant_period_min_participating_epochs_ratio = 0.3` is allowed to be low because stability is required separately. The comment says this ratio has to stay below 0.5 because of directionality.
- [x] Second-wave hand labels from Kamran and Pho (`2025-08-06`) and the `2025-08-08` “Pho-Kamran XdC selections” added onto the working table.
- [ ] The refined exclusive / LxC / SxC filters came back almost empty in a check comment (`2025-07-08`: one exclusive cell, no LxC cells, one SxC cell). The comment treats that count as wrong.

### Contrarian cells

- [ ] Extract cells with a strong exclusivity on laps and the opposite tendency on replays.
  - Source: `SCRATCH/2023-11-15_BatchNotebookExport.py` `2023-10-05`. The same checkbox is in `BatchInteractiveProcessing_2024-12-03.ipynb`.

### Long-duration cells and PBE class

- [x] Test whether clear long-track PBEs go with high LdC (LxC) activity. Inputs named in the comment: `FAT_df`, `across_session_inst_fr_computation_df`, `all_neuron_stats_table`, with the per-epoch dict as an optional upgrade. The markdown heading over that cell is marked with a cross (`2026-10-14`).
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [x] Count, per LdC, how many PBEs are long-like, short-like, or other.
  - Source: same notebook, heading “How many long-like vs. short-like vs. other PBEs does each LdC participate in?”
- [ ] Most-likely decoded position is classified with a long/short track rule. The comment questions that choice (`this is using long/short`).
  - Source: same notebook `2026-09-14`.
- [ ] High-score epochs are `best_overall_quantile >= 0.9`. The comment asks for a real filter and for NaNs to be handled. Several earlier versions of the same filter are commented above the one that runs.
  - Source: same notebook.

### Novel versus familiar, and roam versus sprinkle

- [ ] Drop novel-session points from the across-session bar plot, leaving the non-novel sessions.
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb` markdown `2024-09-10`.
- [ ] `novel_only_lap_only_pos_df` was built and then not used. The comment says the point of that frame was forgotten.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` `2026-03-03`.
- [x] Rat N Day 4 is the open field with two behaviors, `roam` and `sprinkle`, in the same box.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatN_D4OpenField.ipynb`.
- [x] Compare sprinkle and roam as split lab sequences.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatS_D1OpenField.ipynb` `2026-02-06`.
- [x] Compare decoded PBE occupancy between roam and sprinkle.
  - Source: same notebook `2026-02-24`.

### Pre-delta versus post-delta

- [x] Cap the systematic pre/post difference in percent correlation and treat anything larger as an intrinsic bias. The comment shows the cap moved from `0.15` to `0.95`.
  - Source: `PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`.
- [x] Figure 4 summary: animal-equal-weight Wasserstein-1 distance between pre-delta and post-delta, a hierarchical bootstrap confidence interval, and a restricted block permutation. `report_permutation_p` can be turned off when lap exchangeability is not defensible.
  - Source: same notebook `2026-10-20`.
- [x] Sampling-with-replacement bootstrap comparison, following Kamran.
  - Source: same notebook `2025-09-10`.
- [x] Shuffle-significance predicates wired into `df_filter`.
  - Source: same notebook `2026-10-29`.
- [x] Across-session bar graphs of `across_session_inst_fr_computation`.
  - Source: same notebook and `SCRATCH/2023-11-15_BatchNotebookExport.py`, both `2023-10-10`.
- [x] Merge per-session `joined_neruon_fri_df` tables into one across-session frame. The docstring says this still captures more than it should and probably belongs on `AcrossSessionResults` or `AcrossSessionTables`.
  - Source: `PendingNotebookCode.py` `build_and_merge_all_sessions_joined_neruon_fri_df`, under the `2023-10-11` banner.
- [x] Long-track peak location, read back for the across-session table.
  - Source: `SCRATCH/2023-11-15_BatchNotebookExport.py` `2023-10-11 - Get the long peak location`.
- [x] Run `AcrossSessionsVisualizations` for the PhoDiba 2023 figures on every session.
  - Source: same file `2023-10-04`, and the archive notebook.

## Predictive decoding and locality

- [ ] Predictive-coding test. Integrate with a sliding window of the last 30 seconds. For each measured position, ask whether the preceding decode predicted it.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatK_D4OpenField.ipynb` markdown `2025-12-04 - Predictive Coding Test?`.
  - [ ] Kamran’s suspicion, written in that cell: replay should be of places the animal is not at and is not going, to keep those fields fresh, to normalize them, or to consolidate them.
- [ ] Locality: how close a decoded posterior (one time bin, or a range) is to measured position.
  - Source: same notebook, markdown `2025-12-11 - Predictive Coding Follow-up: Locality`.
  - [ ] Ask whether the posterior predicts (it precedes position) or replays (it follows a previous position after a delay), instead of lining up with the current time.
  - [ ] Restrict that decode to non-running epochs.
- [x] Draw past, current-epoch, and future trajectories and their masks (`render_predictive_decoding_with_vispy`).
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` `2026-01-21`.
- [ ] That past/future export is correct inside the current viewport track and does not yet cover all time.
  - Source: same notebook `2025-12-18`.
- [ ] After the decode, compute fine-grained provenance for each posterior and show it beside the posterior in the 3D Silx volume viewer.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_RatK_D4OpenField.ipynb` markdown `2025-12-24`.

## Overlapping replay intervals

- [x] Replay-epoch intervals must not overlap. The file collects three approaches: drop overlaps by earliest end (`eraseOverlapIntervals`), merge overlaps, and `piso` symmetric difference on the epoch `IntervalArray`.
  - Source: `PendingNotebookCode.py` section `2022-12-20 - Overlapping Intervals`, and the later “Build non-overlapping intervals with piso”.
- [ ] Minimum number of groups so that no two overlapping intervals share a group. The problem statement is commented; there is no solver under it.
  - Source: same section (“Divide Intervals Into Minimum Number of Groups”).
- [ ] `start_stop_times_arr` still asserts on overlapping stops. The comment’s guess is that a stop falls on the next start.
  - Source: `SCRATCH/NeuropyPipeline_Visualizations.ipynb` `2022-10-04`.

## Laps

- [ ] Re-estimate laps with `estimation_session_laps(sess)` instead of trusting the stored lap table.
  - Source: `EXTERNAL/TESTING/testing_notebooks/BatchGenerateOutupts-2022-12-15.ipynb` (“Approach: try to compute brand-new laps”).
- [ ] Run `perform_computations` for every config, not only the active one. A nearby comment says the current approach computes the same sessions more than once, and that computation configs are built for one config across all sessions, so they cannot be filtered per session ahead of time.
  - Source: `OpenField/InteractivePipelineLoadFromPickle_Bapun_Day4OpenField.ipynb` `2023-01-15`, `2023-10-31`, `2023-11-13`.
