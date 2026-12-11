---
name: factor posterior flow export
overview: Store posterior-flow trajectories on the existing SpatialSubsequences pipeline result (same in-sample ripple decodes as the spatial tables), export them through SpatialSubsequencesResult.export_csvs, and have the figure consume that stored frame instead of extracting and writing the CSV inline.
todos:
  - id: store-flow-frame
    content: Add posterior_flow_trajectories_df to SpatialSubsequencesResult, _is_complete, and export_csvs (include_flow=True, existing CSV identifier)
    status: completed
  - id: compute-on-ripples
    content: Compute flow inside _extract_spatial_subsequences_on_ripple_decodes on the ripple decodes and require the frame in the validator
    status: completed
  - id: figure-consume
    content: Replace the figure's inline extract/to_csv with export_csvs path plus align_epoch_idx_to_starts for PNG and context-switch
    status: completed
isProject: false
---

# Factor posterior-flow export like spatial subsequences

Posterior flow is still extracted and written inside `figures_export_pbe_4decoder_pseudo2D_concat` on the held-out parent-PBE decodes ([batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) ~7291–7298). Spatial tables already live on `SpatialSubsequences` and are exported by `SpatialSubsequencesResult.export_csvs`. Flow follows that path: computed on the same in-sample ripple decodes, stored on the same result, exported by the same method, then aligned for the figure PNG and context-switch overlay.

No new computation, no second force-recompute flag. `force_recompute_spatial_subsequences` already drops `SpatialSubsequences` and reruns `spatial_subsequence_extraction`.

```mermaid
flowchart LR
  rippleDecodes[InSampleRippleDecodes] --> extractFn["_extract_spatial_subsequences_on_ripple_decodes"]
  extractFn --> stored["SpatialSubsequences: v1, v2, flow"]
  stored --> exportCsvs["export_csvs"]
  exportCsvs --> decoderEpochs[DecoderEpochsCompletion]
  exportCsvs --> figureFn[PBEConcatFigure]
  stored --> align["align_epoch_idx_to_starts"]
  align --> figureFn
```

## Store the frame

In [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py) on `SpatialSubsequencesResult` (~2693):

- Add serialized field `posterior_flow_trajectories_df`.
- Append `('posterior_flow_trajectories_df', '(posterior_flow_trajectories_df)')` to `CSV_FRAME_IDENTIFIERS` so the filename stays `(posterior_flow_trajectories_df)_tbin-…`.
- `_is_complete` also requires that attribute to be a DataFrame (empty is valid). Old pickles that only have the two spatial frames then fail the check and recompute.

`export_csvs` (~2729): add `include_flow: bool = True` (signature stays one line) and put it in `include_by_attr`. Existing callers write the flow CSV with no extra call. Decoder-epochs completion (~1040) already calls `export_csvs` and merges the returned paths, so it picks up the new key.

`align_epoch_idx_to_starts` already keys on `parent_epoch_start` / `epoch_idx`. `extract_flow_trajectories_from_decoded_results` (~4076) writes both, so the figure reuses that method unchanged.

## Compute it with the spatial tables

In `_extract_spatial_subsequences_on_ripple_decodes` ([DirectionalPlacefieldGlobalComputationFunctions.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\ComputationFunctions\MultiContextComputationFunctions\DirectionalPlacefieldGlobalComputationFunctions.py) ~9549):

- After the v1/v2 extracts, call `SpatialSubsequenceExtraction.extract_flow_trajectories_from_decoded_results` on the same `ripple_results`, `decoder_names`, `x_edges_by_decoder`, and `parent_epochs_df`, using the extractor defaults (`coherence_min=0.35`, `max_abs_delta_v_cm=25.0`, `min_bins=3`, `max_lag_cm=80.0`).
- On the empty-decoder branch, still store an empty flow DataFrame (the extractor returns one when `decoder_names` is empty) so `_is_complete` does not loop.
- Pass the frame into the `SpatialSubsequencesResult(...)` constructor.

`_workaround_validate_has_spatial_subsequence_extraction` (~5156) gains the same DataFrame check, so a stored result missing the flow frame is treated as not done and `perform_specific_computation` reruns this function.

## Figure consumes the stored frame

In the `export_spatial_subsequences` block (~7268–7304):

- Delete the second `try` that calls `extract_flow_trajectories_from_decoded_results` and `.to_csv`.
- After `export_csvs`, set `callback_outputs['posterior_flow_trajectories_csv_path']` from `spatial_csv_paths['posterior_flow_trajectories_df']` and `n_posterior_flow_trajectory_rows` from the aligned frame length.
- `posterior_flow_trajectories_df = SpatialSubsequencesResult.align_epoch_idx_to_starts(spatial_pipeline_result.posterior_flow_trajectories_df, displayed_starts)`.

The dual-cmap PNG (~7934) and context-switch `flow_df=` (~7565, ~7953) already use that local variable, so they draw the aligned stored frame on the held-out posteriors. Bin indices can still disagree with the held-out time grid, same as the spatial overlays. Update the figure docstring sentence that still says the held-out decodes run the flow extractor.

On the spatial `except`, also clear `posterior_flow_trajectories_df` and the flow callback keys so a failed ensure does not leave a stale frame.