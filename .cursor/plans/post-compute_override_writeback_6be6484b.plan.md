---
name: Post-compute override writeback
overview: Write all recommended canonical batch override parameters onto stored `computation_config` only after the matching override compute succeeds, so run/skip checks still compare existing results against the requested time-bin size.
todos:
  - id: handler-post-compute-writeback
    content: Move BatchCompletionHandler writeback to after successful batch_extended_computations and expand it to all recommended stored counterparts, with result-tbin match checks
    status: pending
  - id: completion-writeback
    content: After successful PBE flickering and KDIBA train-test completion functions, write their stored computation_config fields and re-save the global pickle if needed
    status: pending
  - id: remove-loadtime-tbin-keypaths
    content: Remove merged tbin keypaths from override_parameters_flat_keypaths_dict in the four ProcessBatchOutputs scripts so load-time update_parameters cannot write bins before compute
    status: pending
isProject: false
---

# Post-compute batch override writeback

## Why timing matters

Override compute currently uses `force_recompute_override_computation_kwargs_dict` while stored `computation_config` can still hold the previous bins. Several later steps decide whether to reuse a result by comparing the **computed result’s** `time_bin_size` with the **requested** size:

- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) reuses `DirectionalDecodersEpochsEvaluations` only when the result laps/ripple bins match the override
- the same file forces a full `EpochComputations` recompute when `epochs_decoding_time_bin_size` differs from the extant result
- [`PBEFlickeringGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/PBEFlickeringGlobalComputationFunctions.py) re-decodes when cached ripple/laps bins differ from the requested flickering bin
- [`directional_train_test_split`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) falls back to stored `directional_train_test_split.laps_decoding_time_bin_size` when the kwarg is `None`

Writing stored bins **before** those checks can make stored config look like the new request while the live result is still the old bin. The current handler writeback at [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py) lines 701-702 does exactly that. Load-time [`update_parameters()`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/Computation.py) would do the same if tbin keypaths stay in `override_parameters_flat_keypaths_dict`.

```mermaid
flowchart TD
    load["load pipeline and qclu/frate update_parameters"] --> compute["override compute with kwargs"]
    compute --> matchCheck["skip or recompute from result tbin vs requested tbin"]
    matchCheck --> success{"override compute succeeded?"}
    success -->|no| keepOld["leave stored computation_config unchanged"]
    success -->|yes| writeback["write stored counterparts"]
    writeback --> save["save global pickle using stored merged tbins"]
```

## Change

### 1. Move and expand the handler writeback

In [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py):

- Remove the pre-compute call to `_writeback_batch_tbin_override_to_computation_config`.
- Replace that helper with `_writeback_batch_overrides_to_computation_config`.
- Call it only after `batch_extended_computations(...)` returns successfully, and **before** `try_compute_global_computations_if_needed` returns, so [`_try_save_global_computations_if_needed`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py) saves the updated stored config and the `-tbin_*` filename.
- If compute raises, or `fail_on_exception` is false and the compute path fails, do not write back.
- Write a field only when that computation’s override kwargs were present **and** the matching result exists after the compute pass. For tbin fields, also require the result bin to match the override.

Stored writebacks from the canonical batch override dict:

- `merged_directional_placefields`: `laps_decoding_time_bin_size`, `ripple_decoding_time_bin_size`
- `non_PBE_epochs_results` onto stored `non_pbe_epochs_results`: `epochs_decoding_time_bin_size`, `training_data_portion`, `frame_divide_bin_size`, `compute_1D`, `compute_2D`, `skip_training_test_split`
- `rank_order_shuffle_analysis`: `num_shuffles`, `minimum_inclusion_fr_Hz`, `included_qclu_values`, `skip_laps`
- `epoch_score_shuffle_analysis` onto stored `wcorr_shuffle_analysis`: `num_shuffles`, `enable_heuristic_shuffle_scoring`, `enable_radon_shuffle_scoring`
- `directional_decoders_evaluate_epochs`: `should_skip_radon_transform`
- `directional_train_test_split`: `laps_decoding_time_bin_size`, `should_filter_inactive_bins_before_split`, `min_num_spikes_per_bin_to_be_considered_active`, `min_num_unique_active_neurons_per_time_bin`, `training_data_portion`, `train_test_full_lap`

Do **not** write run-control flags: `drop_previous_result_and_compute_fresh`, `force_recompute`, `n_jobs`. Do **not** write `enable_spatial_v2_shuffle_scoring`; it has no stored field. `generalized_specific_epochs_decoding` also has no `ComputationKWargParameters` field.

Keep qclu/frate on the existing load-time `update_parameters()` path. Temporary sweep / one-off `perform_specific_computation` kwargs stay unwritten.

### 2. Write completion-only stored fields after those computes succeed

`pbe_flickering_analysis` and KDIBA train/test often run later as completion functions, after the first global save. After the completion-function loop in `on_complete_success_execution_session`:

- If `compute_and_export_pbe_flickering_completion_function` succeeded, write stored `pbe_flickering_analysis` fields from that function’s canonical kwargs: `decoding_time_bin_size`, `conf_thresh`, `strict_conf_thresh`, `include_laps_control`, plus the other stored flickering fields present in those kwargs.
- If `compute_and_export_kdiba_train_test_position_error_completion_function` succeeded, write stored `directional_train_test_split` fields from that function’s kwargs, mapping `active_laps_decoding_time_bin_size` to `laps_decoding_time_bin_size`.
- If either writeback changed stored config, save the global pickle again so the pickle matches the completed result.

These completion writebacks still happen only after the corresponding compute/export succeeded.

### 3. Stop load-time tbin keypath writes

Remove the merged tbin entries from `override_parameters_flat_keypaths_dict` in:

- [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy)
- [`ProcessBatchOutputs_Bapun_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_Bapun_Batch.ipy)
- [`ProcessBatchOutputs.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs.ipy)
- [`ProcessBatchOutputs_NWB_WMaze_Batch.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_NWB_WMaze_Batch.ipy)

Leave `force_recompute_override_computation_kwargs_dict` as the compute override. The handler writeback is what records those values after success.

## Out of scope

- Do not make every `computation_kwargs_list` override write back.
- Do not change sweep deepcopy / temporary decode behavior.
- Do not rename already-written stale `...-tbin_laps250ms_ripple25ms.pkl` files.
- Do not run tests unless asked.
