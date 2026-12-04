---
name: Fig5 FAT join columns
overview: Copy the same PBE/laps time-bin identity columns that FAT exports onto each Figure 5 occupancy-contrib row, taken verbatim from the decoded marginal posterior DataFrame (and its matching context), so a FAT filter can select contrib rows by those keys.
todos:
  - id: passthrough-join-cols
    content: Copy FAT time-bin identity + matching-context columns verbatim onto each contrib row in compute_session_time_bin_occupancy_contrib_df_from_pipeline
    status: completed
  - id: stop-label-fallback
    content: Remove parent_epoch_label synthesis from ripple_idx/lap_idx/label; keep delta_aligned fallback only when the source column is absent
    status: completed
isProject: false
---

# Add FAT-matching join columns to Figure 5 contrib export

The contrib builder in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (`Figure5.compute_session_time_bin_occupancy_contrib_df_from_pipeline`, ~8782) rebuilds a small row dict and only keeps `parent_epoch_label` (with ripple/lap fallbacks). FAT time-bin rows are the same `a_decoded_marginal_posterior_df` plus context columns stamped in [`context_dependent.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\context_dependent.py) (~1287–1352) and [`SingleFatDataframe.build_fat_df`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) (~6234). Those identity columns are created in [`reconstruction.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\reconstruction.py) `_build_multiple_per_time_bin_marginals` (~2173–2241): `parent_epoch_df_idx`, `result_t_bin_idx`, `epoch_id`, `sub_epoch_time_bin_index`, `parent_epoch_id`, `parent_epoch_label`, `parent_epoch_start_t`, `parent_epoch_end_t`, `parent_epoch_duration`, `label` (time-bin row index), `start`, `t_bin_center`, `stop`.

## Change

In the per-time-bin loop, stop synthesizing `parent_epoch_label` from `ripple_idx` / `lap_idx` / `label`. Copy join columns **verbatim** from `a_decoded_marginal_posterior_df` when present (same values FAT writes). Apply to both laps and PBEs so the CSV schema is uniform; PBEs are the ones that join to ripple FAT rows.

Passthrough allowlist (only columns that exist on that posterior DF):

- Epoch/bin identity: `parent_epoch_df_idx`, `result_t_bin_idx`, `epoch_id`, `sub_epoch_time_bin_index`, `parent_epoch_id`, `parent_epoch_label`, `parent_epoch_start_t`, `parent_epoch_end_t`, `parent_epoch_duration`, `label`, `start`, `stop`, `t`, `t_bin_center`
- Time alignment already on the DF: `delta_aligned_start_t`, `pre_post_delta_category`, `time_bin_size` (keep current fallbacks only when the source column is missing: `delta_aligned_start_t = t_bin_center - t_delta`, then `pre_post_delta_category`)
- Do **not** invent `t`. FAT uses `t_bin_center` as the time column unless `t` is already present.

Also stamp context keys from `best_matching_context` (the same dict FAT duplicates onto every row) when not already columns: `trained_compute_epochs`, `pfND_ndim`, `decoder_identifier`, `known_named_decoding_epochs_type`, `masked_time_bin_fill_type`, `data_grain`, `epochs_source`, `included_qclu_values`, `minimum_inclusion_fr_Hz`.

Leave occupancy payload columns unchanged (`soft_occ_*_json`, measured/MAP positions, `xbin_centers_json`, session identity). Aggregators `time_bin_contrib_df_to_occupancy_long_df` / `time_bin_contrib_df_to_session_nested_dicts` ignore extra columns, so they stay as-is.

## Join contract (after re-export)

Filter FAT PBE time bins, then inner-join contrib rows on:

`session_name`, `custom_replay_name`, `time_bin_size`, `parent_epoch_label`, `t_bin_center`

`parent_epoch_df_idx` + `sub_epoch_time_bin_index` match only when both files come from the same mask. Contrib is `masked_time_bin_fill_type='nan_filled'`; many FAT exports are `ignore` or `dropped`, so row-index `label` will not match across those masks. `t_bin_center` + `parent_epoch_label` still do.

Existing `(fig5_time_bin_occupancy_contrib)` CSVs do not have these columns until the batch export is rerun.
