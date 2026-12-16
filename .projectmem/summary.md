# projectmem - Spike3D

_Last updated: 2026-12-15_

## Project purpose
Primary 3D Analysis Package

## Recent issues
- [OPEN] #0002 Win host edge-return ~600ms grab + teleport FX never visible on Win/Mac [mousehop/src/capture.rs:release_capture] (open)
- [OPEN] #0001 copy_or_skip_mutable_file uses st_mtime > instead of >= so equal-mtime staged locals/sidecars are re-copied every batch run (~393s) despite skip_if_dest_newer_or_equal=True [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/pythonScriptTemplating.py:copy_or_skip_mutable_file] (open)

## Decisions
- V2 shuffle significance uses only ss2_mseq_len/tcov/dtrav (longest kept run). ss2_sum_seq_* and the six older ss2_* stay computed and z-scored, including overlays, but are excluded from the significance test. enable_spatial_v2_shuffle_scoring stays default-on; no runs score 0. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py]
- Batch shuffle recompute is continued_run only: epoch_score_shuffle_analysis is added there with drop_previous_result_and_compute_fresh=True. final_run and figure_run do not force-recompute it and do not purge, so they use the continued_run global result. Chain with --phases 12. [Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy]
- Downstream spatial analyses default to SpatialSubsequenceExtraction V2: context_switch_spatial_algorithm='v2', drop_redundant_spatial_runs=True, load_spatial_subsequences_csvs(algorithm='v2'). V1 CSVs still exported; phenotype travel_cm prefers displacement_cm on V2 tables. [batch_user_completion_helpers.py / AcrossSessionResults.py / pbe_traj_phenotypes.py]
- Primary spatial subsequence PNGs (_spatial_subsequences.png, _spatial_subsequences_dual_cmap.png) now use the V2 table when available; V1 is written as _V1.png / _V1_dual_cmap.png sidecars. callback spatial_subsequences_v2_dual_cmap_path aliases the unsuffixed primary when primary is v2. [batch_user_completion_helpers.py figures_export_pbe_4decoder_pseudo2D_concat]
- GL V2 recompute stays two-step in ProcessBatchOutputs_qclus1246789_Only.ipy: --phases 12 recomputes shuffles (drop_previous on continued_run only) and heuristic scoring; --only figures_export_pbe_4decoder_pseudo2D_concat exports V2 spatial CSVs/figures. Shared PBE-concat kwargs now match the V2...
- figures_export_pbe_4decoder_pseudo2D_concat still writes the spatial CSVs and PNGs. It uses SpatialSubsequences from the pipeline via SpatialSubsequencesResult.ensure_computed / export_csvs / align_epoch_idx_to_starts. force_recompute_spatial_subsequences=True rebuilds that result. The...
- Posterior-flow trajectories are stored on SpatialSubsequences from the in-sample ripple decodes and written by SpatialSubsequencesResult.export_csvs as (posterior_flow_trajectories_df)_tbin-…. The PBE figure aligns that frame and no longer extracts or writes the CSV itself. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py]
- Post-hoc V2 shuffle wiring: SCORE_EXTREME_MODE includes all ss2_* so transfer/predicates discover V2; archive notebook cuttoff/predicates prefer sig_ss2_mseq_*; batch green borders prefer V2 primary z when present.
- Standalone heuristic-v2 schematic example data is exported via SpatialSubsequencePosthocExplorer.export_epoch_example_bundle (same H5/CSV path as the epoch browser) and reloaded with load_epoch_example_bundle. First real example: kdiba_gor01_two_2006-6-12_16-53-46 epoch 86 under... [PendingNotebookCode.py:SpatialSubsequencePosthocExplorer.export_epoch_example_bundle]
- plot_heuristic_v2_subsequence_schematic now uses the exported real epoch bundle (kdiba_gor01_two_2006-6-12_16-53-46 epoch 86) instead of synthetic traces; panels are drawn from that bundle's posteriors + V2 debug reasons. [PhoDiba2023Paper.py:plot_heuristic_v2_subsequence_schematic]
- Panel A of plot_heuristic_v2_subsequence_schematic gets a third column: unimodal but track-wide diffuse posterior failure (beside peaked kept and flat/no-position). Prefer a real epoch-bundle bin when one exists. [PhoDiba2023Paper.py:plot_heuristic_v2_subsequence_schematic]
- Panel A of plot_heuristic_v2_subsequence_schematic is a single long_RL posterior heatmap (gray_r) with MAP overlay; PLI-fail bins get red axvspan + red MAP markers and a no-position callout; passing bins keep decoder-colored MAP + position-kept callout. No separate 1D curve columns. [PhoDiba2023Paper.py:plot_heuristic_v2_subsequence_schematic]
- Heuristic-v2 schematic panels A–D follow one decoder (long_RL on epoch 86). B is that decoder's position-like bins with the bin-17 intrusion bridged; D is the trv reject plus both kept sweeps. E stays multi-decoder but is the joint that contains the followed long_RL sweep (joint 0).
- Summary-bar overlay series legend (F4c/S8 extras) placed underneath the axes instead of to the right [PhoDiba2023Paper.plot_fig2_style_summary_four_bar]
- Figure 4 F4c / S8 PBE-only overlay predicates do not add colored overlay or title suffix on Laps panels (export id kept); PBEs still get Heuristic-subsequence title [FigureS8.main_all_figs / PBE_ONLY_OVERLAY_FILTER_PREDICATES]

## Notes
- got subsequence FigS8 working
- S8
- b
- GreatlakesTurboToScratchHelpers.copy_or_skip_mutable_file must use st_mtime >= (not >): copy2 preserves mtime so equal-mtime locals/sidecars would otherwise re-copy every ProcessBatchOutputs stage.
- 2026-12-11 gen_scripts log pull (scratch→apogee, n=3): 14 kdiba q1246789 sessions active. All tbin_25ms Continued+Final SUCCESS (ALL DONE). Latest tbin_75ms Final: 8 SUCCESS (globus_transfer); 6 INCOMPLETE mid-run (5 need 62 more shuffles toward 128; vvp01_one_2006-4-09 still loading). No...
- Post-hoc V2 shuffle path live: SCORE_EXTREME_MODE+transfer cols include ss2_*; notebook cuttoff 2026-12-11 + sig_ss2_mseq_*/sig_any_shuffle_v2_primary_* in included_shuffle_predicate_columns. Still needs fresh ripple_EpochScoreShuffle_df CSVs with ss2_* columns in collected_outputs.
- In plot_heuristic_v2_subsequence_schematic panel A, the low/no-position score annotation uses red (#C62828); the kept/peak score stays foreground gray. [PhoDiba2023Paper.py:plot_heuristic_v2_subsequence_schematic]
- Panel A third column uses real short_LR bin 1 from epoch86 bundle: unimodal-but-diffuse PLI failure (score~0.40, label 'too diffuse', red MAP marker). Layout is 3 columns. [PhoDiba2023Paper.py:plot_heuristic_v2_subsequence_schematic]
- High-confidence PPC dead-code catalog at Spike3D/scripts/catalogs/ppc_dead_code_catalog.json (9 safe_delete + 2 review_pickle_compat). Seeded from UNUSED/_OLD filenames and @function_attributes tags; zero-ref check across PPC+Spike3D. No deletions yet.
- plot_fig2_style_summary_four_bar series_legend: fig.legend upper-center under axes (separate panels) / ax.legend bbox (0.5,-0.18) combined; subplots_adjust bottom=0.28 not right=0.70 [PhoDiba2023Paper.plot_fig2_style_summary_four_bar]

## Key files
- `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`
- `EXTERNAL/LinkedFiguresPilot/linked_figures.py`
- `EXTERNAL/LinkedFiguresPilot/figure_manifest.toml`
- `EXTERNAL/LinkedFiguresPilot/sync_figures.py`
- `EXTERNAL/LinkedFiguresPilot/README.md`
- `EXTERNAL/LinkedFiguresPilot/tests/test_linked_figures.py`
- `uv.lock`
- `pyproject.toml`
- `pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py`
- `2026-09-14_GreatlakesBatchRunInstructions.md`
- `.cursor/plans/post-complete_globus_transfer_58336619.plan.md`
- `.cursor/plans/epoch_browser_find_nearest_time_3b9712f5.plan.md`
- `EXTERNAL/LinkedFiguresPilot/tests/conftest.py`
- `EXTERNAL/VSCode_Workspaces/.gitignore`
- `EXTERNAL/LinkedFiguresPilot/.gitignore`
- `EXTERNAL/VectorCraft_Scripting/README.md`
- `EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/scripts/__init__.py`
- `.claude/settings.local.json`
- `EXTERNAL/LinkedFiguresPilot/tests/test_sync_figures.py`
- `scripts/copy_collected_outputs.py`

## Open questions
- None logged yet.
