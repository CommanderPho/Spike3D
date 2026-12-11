# projectmem - Spike3D

_Last updated: 2026-12-11_

## Project purpose
Primary 3D Analysis Package

## Recent issues
- [OPEN] #0001 copy_or_skip_mutable_file uses st_mtime > instead of >= so equal-mtime staged locals/sidecars are re-copied every batch run (~393s) despite skip_if_dest_newer_or_equal=True [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/pythonScriptTemplating.py:copy_or_skip_mutable_file] (open)

## Decisions
- V2 shuffle significance uses only ss2_mseq_len/tcov/dtrav (longest kept run). ss2_sum_seq_* and the six older ss2_* stay computed and z-scored, including overlays, but are excluded from the significance test. enable_spatial_v2_shuffle_scoring stays default-on; no runs score 0. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py]
- Batch shuffle recompute is continued_run only: epoch_score_shuffle_analysis is added there with drop_previous_result_and_compute_fresh=True. final_run and figure_run do not force-recompute it and do not purge, so they use the continued_run global result. Chain with --phases 12. [Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy]
- Downstream spatial analyses default to SpatialSubsequenceExtraction V2: context_switch_spatial_algorithm='v2', drop_redundant_spatial_runs=True, load_spatial_subsequences_csvs(algorithm='v2'). V1 CSVs still exported; phenotype travel_cm prefers displacement_cm on V2 tables. [batch_user_completion_helpers.py / AcrossSessionResults.py / pbe_traj_phenotypes.py]
- Primary spatial subsequence PNGs (_spatial_subsequences.png, _spatial_subsequences_dual_cmap.png) now use the V2 table when available; V1 is written as _V1.png / _V1_dual_cmap.png sidecars. callback spatial_subsequences_v2_dual_cmap_path aliases the unsuffixed primary when primary is v2. [batch_user_completion_helpers.py figures_export_pbe_4decoder_pseudo2D_concat]
- GL V2 recompute stays two-step in ProcessBatchOutputs_qclus1246789_Only.ipy: --phases 12 recomputes shuffles (drop_previous on continued_run only) and heuristic scoring; --only figures_export_pbe_4decoder_pseudo2D_concat exports V2 spatial CSVs/figures. Shared PBE-concat kwargs now match the V2...
- figures_export_pbe_4decoder_pseudo2D_concat still writes the spatial CSVs and PNGs. It uses SpatialSubsequences from the pipeline via SpatialSubsequencesResult.ensure_computed / export_csvs / align_epoch_idx_to_starts. force_recompute_spatial_subsequences=True rebuilds that result. The...
- Posterior-flow trajectories are stored on SpatialSubsequences from the in-sample ripple decodes and written by SpatialSubsequencesResult.export_csvs as (posterior_flow_trajectories_df)_tbin-…. The PBE figure aligns that frame and no longer extracts or writes the CSV itself. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py]
- Heuristic-v2 methods figure is plot_heuristic_v2_subsequence_schematic in PhoDiba2023Paper.py: one short example per rule, asserted against extract_spatial_subsequences(algorithm='v2') at production defaults. SVG under Figures/UneditedSources/Figure - Heuristic V2 Subsequence/. [pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py]

## Notes
- export_decoded_posteriors_h5 alongside current
- spatial_subseq_steps_epoch_start_ts
- delta aligned columns
- spatial_subseq_steps_epoch_start_t_dict
- bb
- gg
- got subsequence FigS8 working
- S8
- b
- GreatlakesTurboToScratchHelpers.copy_or_skip_mutable_file must use st_mtime >= (not >): copy2 preserves mtime so equal-mtime locals/sidecars would otherwise re-copy every ProcessBatchOutputs stage.

## Key files
- `EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`
- `EXTERNAL/LinkedFiguresPilot/linked_figures.py`
- `EXTERNAL/LinkedFiguresPilot/figure_manifest.toml`
- `EXTERNAL/LinkedFiguresPilot/README.md`
- `EXTERNAL/LinkedFiguresPilot/tests/test_linked_figures.py`
- `EXTERNAL/LinkedFiguresPilot/sync_figures.py`
- `pyproject.toml`
- `uv.lock`
- `pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py`
- `2026-09-14_GreatlakesBatchRunInstructions.md`
- `.cursor/plans/post-complete_globus_transfer_58336619.plan.md`
- `.cursor/plans/epoch_browser_find_nearest_time_3b9712f5.plan.md`
- `EXTERNAL/VSCode_Workspaces/.gitignore`
- `EXTERNAL/LinkedFiguresPilot/tests/conftest.py`
- `EXTERNAL/LinkedFiguresPilot/.gitignore`
- `EXTERNAL/VectorCraft_Scripting/README.md`
- `EXTERNAL/VectorCraft_Scripting/src/vectorcraft_scripting/scripts/__init__.py`
- `EXTERNAL/LinkedFiguresPilot/tests/test_sync_figures.py`
- `.claude/settings.local.json`
- `scripts/copy_gen_scripts_logs.py`

## Open questions
- None logged yet.
