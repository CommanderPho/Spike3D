---
name: flow metric batch export
overview: Run posterior-flow trajectory detection beside the existing spatial-subsequence export during the PBE concat batch, writing its own CSV and a per-decoder Blues/Reds full-timeline figure.
todos:
  - id: extract-flow-epochs
    content: Add extract_flow_trajectories_from_decoded_results that stamps epoch identity onto detect_posterior_flow_trajectories rows
    status: completed
  - id: per-decoder-dual-cmap
    content: Add per_decoder_member_mask and title args to save_full_timeline_dual_cmap_png without changing the spatial call
    status: completed
  - id: batch-flow-export
    content: Write (posterior_flow_trajectories_df) CSV and _posterior_flow_trajectories_dual_cmap.png from the PBE concat completion, in a separate try
    status: completed
  - id: flow-batch-test
    content: Test epoch stamping and per-decoder masks on a ramp vs uniform decoder pair
    status: completed
isProject: false
---

# Batch export for posterior-flow trajectories

## What stays

Existing `(spatial_subsequences_df)` CSV, `_spatial_subsequences.png`, `_spatial_subsequences_dual_cmap.png`, and the step explainer are unchanged. Flow detection does not feed those files.

## New outputs

Written from the same `export_spatial_subsequences` block in [`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) (~7034 and ~7494), using the parent-PBE 1D decodes already held in `spatial_decoder_results_ref`:

- CSV: `(posterior_flow_trajectories_df)_tbin-<dt>.csv` via `build_complete_session_identifier_filename_string`
- Figure: `{combined_image_basename}_posterior_flow_trajectories_dual_cmap.png`
- Title: `Posterior flow trajectories (Blues=flow run, Reds=remainder)`
- Callback keys: `posterior_flow_trajectories_csv_path`, `n_posterior_flow_trajectory_rows`, `posterior_flow_trajectories_dual_cmap_path`

Same Blues/Reds meaning as the spatial dual-cmap figure (detected vs not). The filename and title name the method.

## Computation

Add `SpatialSubsequenceExtraction.extract_flow_trajectories_from_decoded_results` in [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py). For each parent epoch and each decoder, call the existing `detect_posterior_flow_trajectories` on that decoder's `(n_pos, n_t)` posterior and that decoder's `x_edges` (long and short tracks differ). Stamp `epoch_idx`, `parent_epoch_start`, `parent_epoch_stop`, `decoder_name`.

CSV columns are the flow columns plus those three epoch fields: `start_bin`, `end_bin`, `start_t`, `end_t`, `direction`, `n_bins`, `travel_cm`, `smoothness`, `detail`, `mean_coherence`, `score`.

Own `try/except` after the spatial CSV write. A flow failure prints a warning and leaves the spatial dataframe and figures alone. An empty result still writes a header-only CSV.

## Figure

`save_full_timeline_dual_cmap_png` keeps its current joint-window mask and title when called as it is today.

Add two optional arguments, defaulting so the existing spatial call is unchanged:

- `per_decoder_member_mask=False`. When `True`, each row's blue columns come only from that `decoder_name`'s `start_bin`/`end_bin` runs. A flow run on `long_LR` does not turn the other three decoders blue.
- `title=None`. `None` keeps the current spatial title. The flow call passes the flow title.

Export this figure whenever the decoder results exist, including zero flow rows (all reds). Do not nest it inside the `len(spatial_subsequences_df) > 0` branch.

## Test

Extend [`tests/test_posterior_flow_trajectories.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\tests\test_posterior_flow_trajectories.py): one epoch, `long_LR` ramp and `short_LR` uniform, through `extract_flow_trajectories_from_decoded_results`. Assert rows are only `long_LR` and carry `epoch_idx`. Assert the per-decoder member mask is true on the ramp bins for `long_LR` and false everywhere for `short_LR`.
