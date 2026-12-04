---
name: Strict heuristic occupancy filter
overview: After the new contrib CSVs are loaded, copy every lap row through unchanged and keep only those PBE time bins whose parent epoch passes `is_heuristic_passing` on the same ripple time-bin rows Figure S8 uses. Unmatched PBE rows abort; nothing else is used to build Figure 5.
todos: []
isProject: false
---

# Strict `is_heuristic_passing` filter for Figure 5

`is_heuristic_passing` is not a column on the contrib CSV. It is the notebook predicate in [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) (the `_heuristic_col` / `additional_filter_predicates['is_heuristic_passing']` cell): on a time-bin DF it reads `parent_epoch_HIGHEST_mseq_len_ignoring_intrusions` and `parent_epoch_HIGHEST_mseq_tcov` (thresholds 4 and 0.1). Those columns are copied onto every time bin of a PBE by `add_parent_epoch_heuristic_columns_to_time_bin_df` in the Figure S8 prep cell. A passing epoch therefore keeps all of its time bins.

The new contrib export copies the same identity columns the ripple time-bin / FAT rows already have (`parent_epoch_label`, `t_bin_center`, `time_bin_size`, …). Use those. Do not rebuild occupancy, do not fall back to `(fig5_occupancy)`, and do not treat an unmatched PBE row as failing or passing.

## Required inputs (assert, do not fill in)

- Contrib: `file_type == 'fig5_time_bin_occupancy_contrib'` at the chosen `time_bin_size`. Required columns: `epoch_type`, `session_name`, `custom_replay_name`, `time_bin_size`, `parent_epoch_label`, `t_bin_center`, and the context columns stamped from the posterior (`decoder_identifier`, `known_named_decoding_epochs_type`, `masked_time_bin_fill_type`, `data_grain`, `trained_compute_epochs`). Missing column → stop.
- Ripple time bins: `all_sessions_ripple_time_bin_df` after the S8 cell that already attached `parent_epoch_HIGHEST_mseq_len_ignoring_intrusions` and `parent_epoch_HIGHEST_mseq_tcov`. If those columns are absent, stop. Do not call `adding_mld_columns` or the parent-epoch join from the Figure 5 cell.
- `additional_filter_predicates['is_heuristic_passing']` already defined. If missing, stop.

## Laps are not filtered

Split contrib on `epoch_type` first. Every `epoch_type == 'laps'` row is copied into the heuristic-filtered frame with the same row count. Do not run `is_heuristic_passing` on laps, do not join laps to the ripple time-bin DF, and do not apply duration, track-body, preplay, or any other predicate to them.

## Constrain PBE rows only

Contrib PBEs are `epoch_type == 'PBEs'` from `masked_time_bin_fill_type='nan_filled'`, `decoder_identifier='pseudo2D'`, `known_named_decoding_epochs_type='pbe'`, `data_grain='per_time_bin'`, `trained_compute_epochs='laps'`.

Filter `all_sessions_ripple_time_bin_df` to that same context and to `np.isclose(time_bin_size, <chosen>)`. If that slice is empty, stop. `label` (flattened row index) is not a join key across masks; do not use it. This constraint is only for the PBE side of the join.

## Join, then keep

Join keys, exact values, no rounding and no `_`/`-` rewrite:

`session_name`, `custom_replay_name`, `time_bin_size`, `parent_epoch_label`, `t_bin_center`

1. `passing = ripple_tbin_df.loc[is_heuristic_passing(ripple_tbin_df)]` with only the join keys (drop duplicates on those keys; if `drop_duplicates` removes rows, the keys are not unique — stop).
2. Left-merge contrib PBE rows to `passing` with `indicator=True`.
3. Assert every contrib PBE row is `both` or `left_only` against the **full** constrained ripple time-bin DF (not only the passing subset): one match, no duplicates (`validate='one_to_one'` / length unchanged). Any contrib PBE row with no ripple partner means the exports are not the same bins — stop. Do not `fillna`.
4. Heuristic-filtered contrib = the untouched laps block concatenated with PBE rows whose join key is in `passing`. Assert `len(laps_out) == len(laps_in)`.
5. `decoded_seconds_by_session_dict['heuristic-filtered'] = Figure5.time_bin_contrib_df_to_session_nested_dicts(filtered_contrib, filter_predicate=None, time_bin_size=time_bin_size)`.

`decoded_seconds_by_session_dict['all']` stays the unfiltered contrib sum. `heuristic-filtered` drops non-passing PBE time bins only. Lap rows in `all` and `heuristic-filtered` are the same rows.
