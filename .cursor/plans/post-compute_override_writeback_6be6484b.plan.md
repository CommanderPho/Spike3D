---
name: Post-compute override writeback
overview: Merged `--tbin` writeback already happens only after `DirectionalMergedDecoders` matches the override. Remaining work is to apply that same post-match rule to the other recommended stored counterparts, including completion-only flickering and train-test fields.
todos:
  - id: handler-post-compute-writeback
    content: Expand the landed post-match handler writeback from merged tbins to the other recommended stored counterparts, keeping the later-failure match check
    status: completed
  - id: completion-writeback
    content: After successful PBE flickering and KDIBA train-test completion functions, write their stored computation_config fields and re-save the global pickle if needed
    status: completed
  - id: remove-loadtime-tbin-keypaths
    content: Remove merged tbin keypaths from override_parameters_flat_keypaths_dict in the four ProcessBatchOutputs scripts so load-time update_parameters cannot write bins before compute
    status: completed
isProject: false
---

# Post-compute batch override writeback

## Already landed

Commits `23aa49031` (`pyPhoPlaceCellAnalysis`) and `6410bc0b` (`Spike3D`), both titled `proper tbin writeback`, already did the merged-tbin half of this plan.

- Pre-compute writeback is gone from [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py).
- `_writeback_batch_tbin_override_to_computation_config` now writes `computation_config.merged_directional_placefields` only when live `DirectionalMergedDecoders` laps/ripple bins already match the override.
- That helper runs after `batch_extended_computations(...)`, and also in the `except` path so a later failure such as `spatial_subsequence_extraction` still records the bins if the merged tbin recompute itself succeeded.
- Load-time tbin keypaths are already gone from all four `ProcessBatchOutputs*.ipy` scripts. `force_recompute_override_computation_kwargs_dict` remains the compute override.

Do not redo that merged-tbin move. Expand from the landed helper and its match/later-failure rules.

## Why timing still matters for the remaining fields

Override compute still uses kwargs while several stored fields can stay stale. Skip/recompute checks compare the **computed result** with the **requested** size, not the stored config:

- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) reuses `DirectionalDecodersEpochsEvaluations` only when the result laps/ripple bins match the override
- the same file forces a full `EpochComputations` recompute when `epochs_decoding_time_bin_size` differs from the extant result
- [`PBEFlickeringGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/PBEFlickeringGlobalComputationFunctions.py) re-decodes when cached ripple/laps bins differ from the requested flickering bin
- [`directional_train_test_split`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) falls back to stored `directional_train_test_split.laps_decoding_time_bin_size` when the kwarg is `None`

Writing those stored fields before the matching result exists can make stored config look like the new request while the live result is still the old one.

```mermaid
flowchart TD
    load["load pipeline and existing qclu/frate keypaths"] --> compute["override compute with kwargs"]
    compute --> matchCheck["skip or recompute from result vs requested"]
    matchCheck --> mergedMatch{"DirectionalMergedDecoders matches override tbins?"}
    mergedMatch -->|yes| mergedWrite["already landed: write merged stored tbins"]
    mergedMatch -->|no| keepMerged["leave merged stored tbins unchanged"]
    mergedWrite --> otherMatch{"other override results match?"}
    keepMerged --> otherMatch
    otherMatch -->|yes| otherWrite["remaining: write other stored counterparts"]
    otherMatch -->|no| keepOther["leave those stored fields unchanged"]
    otherWrite --> save["save global pickle"]
    keepOther --> save
```

## Remaining change

### 1. Expand the landed handler writeback

In [`BatchCompletionHandler.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/BatchCompletionHandler.py):

- Keep the current post-compute / except-path call sites.
- Expand `_writeback_batch_tbin_override_to_computation_config` into a broader helper, or add sibling helpers, that write the other recommended stored counterparts with the same rule: write a group only when that group's live result already matches the override.
- A later failure still writes any group whose own result already matches, then the existing error handling continues.
- Do not write a group when the loaded result is missing or still at another bin / other stored identity.

Additional stored writebacks from the canonical batch override dict:

- `non_PBE_epochs_results` onto stored `non_pbe_epochs_results`: `epochs_decoding_time_bin_size`, `training_data_portion`, `frame_divide_bin_size`, `compute_1D`, `compute_2D`, `skip_training_test_split`. For the tbin field, require `EpochComputations.epochs_decoding_time_bin_size` to match.
- `rank_order_shuffle_analysis`: `num_shuffles`, `minimum_inclusion_fr_Hz`, `included_qclu_values`, `skip_laps`
- `epoch_score_shuffle_analysis` onto stored `wcorr_shuffle_analysis`: `num_shuffles`, `enable_heuristic_shuffle_scoring`, `enable_radon_shuffle_scoring`
- `directional_decoders_evaluate_epochs`: `should_skip_radon_transform`
- `directional_train_test_split`, when that computation ran in the global include list: `laps_decoding_time_bin_size`, `should_filter_inactive_bins_before_split`, `min_num_spikes_per_bin_to_be_considered_active`, `min_num_unique_active_neurons_per_time_bin`, `training_data_portion`, `train_test_full_lap`. For the tbin field, require `TrainTestSplit.laps_decoding_time_bin_size` to match.

Do **not** write run-control flags: `drop_previous_result_and_compute_fresh`, `force_recompute`, `n_jobs`. Do **not** write `enable_spatial_v2_shuffle_scoring`; it has no stored field. `generalized_specific_epochs_decoding` also has no `ComputationKWargParameters` field.

Keep existing load-time `update_parameters()` writes for qclu/frate, and the current qclus `wcorr_shuffle_analysis` keypaths. Do not put tbin keypaths back into `override_parameters_flat_keypaths_dict`. Temporary sweep / one-off `perform_specific_computation` kwargs stay unwritten.

### 2. Write completion-only stored fields after those computes succeed

`pbe_flickering_analysis` and KDIBA train/test often run later as completion functions, after the first global save. After the completion-function loop in `on_complete_success_execution_session`:

- If `compute_and_export_pbe_flickering_completion_function` succeeded and the live flickering result matches the requested bin, write stored `pbe_flickering_analysis` fields from that function’s canonical kwargs: `decoding_time_bin_size`, `conf_thresh`, `strict_conf_thresh`, `include_laps_control`, plus the other stored flickering fields present in those kwargs.
- If `compute_and_export_kdiba_train_test_position_error_completion_function` succeeded and `TrainTestSplit` matches the requested laps bin, write stored `directional_train_test_split` fields from that function’s kwargs, mapping `active_laps_decoding_time_bin_size` to `laps_decoding_time_bin_size`.
- If either writeback changed stored config, save the global pickle again so the pickle matches the completed result.

These completion writebacks still happen only after the corresponding compute/export succeeded and the live result matches.

## Out of scope

- Do not redo the already-landed merged-tbin post-match writeback or re-add load-time tbin keypaths.
- Do not make every `computation_kwargs_list` override write back.
- Do not change sweep deepcopy / temporary decode behavior.
- Do not rename already-written stale `...-tbin_laps250ms_ripple25ms.pkl` files.
- Do not run tests unless asked.
