---
name: Pipeline spatial subsequences
overview: Compute the V1 and V2 spatial-subsequence tables inside a new global computation that runs right after heuristic scoring, store them on the global pickle, and export the same CSVs the heuristic completion already writes. The figure export stops being the source of those tables.
todos:
  - id: result-and-computation
    content: Add SpatialSubsequencesResult and spatial_subsequence_extraction global computation on the ripple decodes, with a v2 pseudo2D mass-share decode that is not stored
    status: completed
  - id: csv-export
    content: Export the stored v1 and v2 frames from compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function using the existing CSV identifiers
    status: completed
  - id: batch-wire
    content: Add spatial_subsequence_extraction to continued/final includelists, the tbin force-recompute list, and the PBE-concat --only recipe
    status: completed
  - id: figure-stop-owning
    content: Stop the figure completion from extracting or writing the canonical spatial CSVs; read SpatialSubsequences for context-switch gating
    status: completed
isProject: false
---

# Save spatial subsequences with the heuristic pipeline result

The spatial tables are still built inside `figures_export_pbe_4decoder_pseudo2D_concat_completion_function` on a held-out re-decode, then written only as CSVs. Raw heuristic subsequences already follow a different path: `_decoded_epochs_heuristic_scoring` stores `Heuristics` on the global result, and `compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function` writes `(ripple_heuristic_subsequences_df)_tbin-…csv`.

The new tables use that same path. They are extracted from the in-sample ripple decodes already on `DirectionalDecodersEpochsEvaluations` (the decodes heuristic scoring just used), not from the figure’s held-out re-decode. One extra pseudo2D decode on those same ripple epochs supplies the V2 mass share. The pseudo2D posterior is not stored.

```mermaid
flowchart LR
  rippleDecodes["DirectionalDecodersEpochsEvaluations ripple decodes"] --> heur["directional_decoders_epoch_heuristic_scoring"]
  heur --> spatial["spatial_subsequence_extraction"]
  rippleDecodes --> spatial
  merged["DirectionalMergedDecoders pseudo2D decoder"] --> spatial
  spatial --> pkl["global pickle SpatialSubsequences"]
  pkl --> csv["CSV export beside ripple_heuristic_subsequences_df"]
```

## New result and computation

In [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py), add `SpatialSubsequencesResult(ComputedResult)` next to `HeuristicsResult`, with serialized fields `spatial_subsequences_df` and `spatial_subsequences_v2_df` (empty frames are valid).

In [DirectionalPlacefieldGlobalComputationFunctions.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\ComputationFunctions\MultiContextComputationFunctions\DirectionalPlacefieldGlobalComputationFunctions.py), add a global function immediately after `_decoded_epochs_heuristic_scoring` (precedence `1002.2`):

- `short_name='spatial_subsequence_extraction'`
- `requires_global_keys=['Heuristics', 'DirectionalDecodersEpochsEvaluations', 'DirectionalMergedDecoders', 'DirectionalLaps']`
- `provides_global_keys=['SpatialSubsequences']`
- Validator returns false when `SpatialSubsequences` is missing or either dataframe attribute is missing, so an old pickle recomputes once the name is in the includelist.
- Body calls `SpatialSubsequenceExtraction.extract_from_decoded_results` twice on `decoder_ripple_filter_epochs_decoder_result_dict`: `algorithm='v1'`, then `algorithm='v2'` with `pseudo2d_result` from `all_directional_pf1D_Decoder.decode_specific_epochs` on those ripple epochs. Parameters match the current figure call: `same_thresh_cm = long_LR track length * 0.05`, `max_ignore_bins=2`, `max_jump_distance_cm=60`. V2 optional gates stay off.

## CSV export, same place as the heuristic subsequence CSV

In `compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function` ([batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) around the `(ripple_heuristic_subsequences_df)` export), write the stored frames with the existing identifiers `(spatial_subsequences_df)_tbin-…` and `(spatial_subsequences_v2_df)_tbin-…` so `load_spatial_subsequences_csvs` keeps working. Skip a frame only when it is missing; write an empty frame when the computation produced one.

## Batch so `--phases 12` actually runs it

- [pythonScriptTemplating.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\pythonScriptTemplating.py): add `spatial_subsequence_extraction` immediately after `directional_decoders_epoch_heuristic_scoring` in the continued_run and final_run includelists.
- [ProcessBatchOutputs_qclus1246789_Only.ipy](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy): add it to `_tbin_dependent_force_recompute_override_computations_includelist` so continued and final discard the missing/stale result. Add it to the `figures_export_pbe_4decoder_pseudo2D_concat` recipe includelist (with `directional_decoders_evaluate_epochs` and `directional_decoders_epoch_heuristic_scoring`) and to that recipe’s force-recompute list. Update the step-1 call-example note: the phase chain now also writes the two spatial CSVs.

`continued_run` already saves the `-tbin_*ms` global pickle, so `SpatialSubsequences` is in that pickle. Posterior-flow extraction stays in the figure function.

## Figure export stops owning the tables

In `figures_export_pbe_4decoder_pseudo2D_concat_completion_function`, remove the `extract_from_decoded_results` calls and their `to_csv` writes. Context-switch gating reads `computed_data['SpatialSubsequences'].spatial_subsequences_v2_df` (the recipe’s `context_switch_spatial_algorithm='v2'` / `drop_redundant_spatial_runs=True` stay). If the result is absent, call `perform_specific_computation(['spatial_subsequence_extraction'])` once.

Bin-aligned PNGs (dual-cmap, outcome concat, steps) still extract locally from the held-out posteriors they draw, and they do not write CSVs. Those images stay aligned to the held-out decode; the pickled and exported tables are the in-sample ripple-decode tables, same epochs as `ripple_heuristic_subsequences_df`.
