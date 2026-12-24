---
name: Post-success tbin writeback
overview: Move the batch tbin stored-parameter writeback so it runs only after `merged_directional_placefields` has successfully recomputed at the override bin sizes, and stop the load-time keypaths from rewriting stored bins before that recompute.
todos:
  - id: move-writeback
    content: Move handler tbin writeback to after merged_directional_placefields succeeds at the override bins, including the later-failure path
    status: completed
  - id: remove-early-keypaths
    content: Remove tbin keypaths from override_parameters_flat_keypaths_dict in the four ProcessBatchOutputs scripts
    status: completed
isProject: false
---

# Write back tbin only after successful override recompute

## Problem

The current handler writeback runs immediately after global config exists, before compute. That rewrites stored bins even when:

- the override recompute has not finished or later fails
- a loaded global pickle still holds results computed at another bin

Load-time `override_parameters_flat_keypaths_dict` tbin entries have the same early-write problem.

## Change

Keep temporary sweep / one-off override recomputes unchanged. Make batch writeback conditional on a successful `merged_directional_placefields` result at the override bins.

### 1. Remove the pre-compute writeback

In [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py), delete the call that currently runs right after config init:

```python
self._writeback_batch_tbin_override_to_computation_config(...)
```

### 2. Write back only after the override tbin result exists

After `batch_extended_computations(...)` in `try_compute_global_computations_if_needed`:

- Read the override laps/ripple sizes from `force_recompute_override_computation_kwargs_dict['merged_directional_placefields']`.
- Require `DirectionalMergedDecoders` to be present.
- Compare `DirectionalMergedDecoders.laps_decoding_time_bin_size` / `.ripple_decoding_time_bin_size` to those override values. Skip a side whose override is `None`.
- Only if the computed result matches, write those values onto `computation_config.merged_directional_placefields`.

If `batch_extended_computations` raises, still inspect the live `DirectionalMergedDecoders` result. Write back only when that result already matches the override bins, then re-raise. That matches the chosen rule: a later failure such as `spatial_subsequence_extraction` does not block writeback if the tbin recompute itself succeeded.

Do not write back when the loaded result is still at another bin.

### 3. Stop load-time tbin keypath writeback

Remove the tbin entries added earlier from `override_parameters_flat_keypaths_dict` in:

- [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy)
- [`ProcessBatchOutputs_Bapun_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_Bapun_Batch.ipy)
- [`ProcessBatchOutputs.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs.ipy)
- [`ProcessBatchOutputs_NWB_WMaze_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_NWB_WMaze_Batch.ipy)

Leave `force_recompute_override_computation_kwargs_dict` as the compute override. The handler writeback becomes the only stored-parameter update for this batch tbin case.

## Out of scope

- Do not change sweep deepcopy behavior or one-off `perform_specific_computation` kwargs.
- Do not rename existing mixed-suffix global pickles.
- Do not run tests unless asked.
