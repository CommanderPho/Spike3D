---
name: Batch tbin writeback
overview: Write the batch `--tbin` laps/ripple sizes into the pipeline’s stored `computation_config` after global results are loaded, without changing temporary multi-tbin override recomputes that must leave the original stored bins alone.
todos:
  - id: handler-writeback
    content: In BatchCompletionHandler, after computation_config exists, write batch force-recompute merged_directional_placefields laps/ripple tbins onto stored config
    status: completed
  - id: batch-keypaths
    content: Add merged_directional_placefields laps/ripple tbin keypaths to override_parameters_flat_keypaths_dict in the four ProcessBatchOutputs scripts
    status: completed
isProject: false
---

# Batch tbin stored-parameter writeback

## Why the stored bins stay at 250/25 ms

Your suspicion is right for the temporary/sweep paths, and that is why a global “always write back override kwargs” change would be wrong.

- [`perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) deepcopies `DirectionalMergedDecoders` and re-decodes each sweep bin on the copy. It does not rewrite the live pipeline’s stored bins.
- Other completion functions can call `perform_specific_computation(..., computation_kwargs_list=[{laps/ripple tbin overrides}])` on the live pipeline. Those calls currently also do **not** write kwargs back into `computation_config`. That keeps a one-off recompute from silently changing the pipeline’s recorded bin sizes.

The batch `--tbin` run is different: it is the canonical compute for that bin, and the saved global pickle name is derived from stored `computation_config.merged_directional_placefields` bins. Today `--tbin` only goes into `force_recompute_override_computation_kwargs_dict`, so the decode runs at 16 ms while the stored fields stay at the defaults `0.25` / `0.025`.

Load-time [`update_parameters()`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/Computation.py) is not enough by itself. The handler later loads the global pickle, which can replace `computation_config`, or builds a fresh default config if load fails. Writeback has to happen **after** that config is in place.

```mermaid
flowchart TD
    tbin["batch --tbin"] --> kwargs["force_recompute kwargs 16ms"]
    tbin --> stored["computation_config stored bins"]
    kwargs --> decode["merged_directional_placefields decode"]
    loadGlobal["handler loads or rebuilds global config"] --> stored
    stored --> saveName["custom_save_pipeline_as filename"]
    decode --> result["computed result is 16ms"]
    stored -.->|"today: still 250/25"| saveName
```

## Fix

Keep temporary override recomputes as they are. Add an explicit batch writeback of the canonical tbin values.

### 1. Handler writeback after global config exists

In [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py), after the existing “ensure `computation_config`” block and before extended computations:

- Read `force_recompute_override_computation_kwargs_dict['merged_directional_placefields']`.
- If `laps_decoding_time_bin_size` and/or `ripple_decoding_time_bin_size` are present and not `None`, write those values onto `curr_active_pipeline.global_computation_results.computation_config.merged_directional_placefields`.
- Do this only for the batch handler’s canonical force-recompute kwargs. Do **not** add writeback to `perform_specific_computation()` or to the sweep deepcopy path.

This is the writeback that actually survives global load / config rebuild, so `save_custom_session_files_completion_function` will name a 16 ms run `...-tbin_16ms.pkl`.

### 2. Declare the same stored params in the batch scripts

Add the tbin keypaths to each batch script’s `override_parameters_flat_keypaths_dict`, matching the existing qclu/frate stored-parameter pattern:

- [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy)
- [`ProcessBatchOutputs_Bapun_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_Bapun_Batch.ipy)
- [`ProcessBatchOutputs.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs.ipy)
- [`ProcessBatchOutputs_NWB_WMaze_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_NWB_WMaze_Batch.ipy)

```python
'merged_directional_placefields.laps_decoding_time_bin_size': laps_decoding_time_bin_size,
'merged_directional_placefields.ripple_decoding_time_bin_size': ripple_decoding_time_bin_size,
```

Leave `force_recompute_override_computation_kwargs_dict` as the compute override. The new keypaths record the same values as stored parameters.

## Out of scope

- Do not make every `computation_kwargs_list` override write back.
- Do not change the sweep’s deepcopy/temporary decode behavior.
- Do not rename or migrate already-written `...-tbin_laps250ms_ripple25ms.pkl` files in this change.
- Do not run tests unless you ask.

## Expected result after the next batch regenerate/run

A `--tbin 0.016` Continued save should write:

`global_computation_results_...-tbin_16ms.pkl`

because stored laps and ripple bins will both be `0.016`. Temporary multi-tbin sweeps will still leave the pipeline’s stored bins unchanged.
