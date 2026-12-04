---
name: Fig5 time-bin contrib export
overview: Replace the default batch Figure 5 CSV with a time-bin contribution export that is a strict superset of (fig5_occupancy) — existing aggregated figures remain fully computable post-hoc, including after additional_filter_predicates.
todos:
  - id: figure5-contrib-compute-export
    content: Add contrib DF compute (MAP + measured + 4-decoder soft vectors) + export kind switch + aggregators that rebuild fig5_occupancy / nested dicts in PhoDiba2023Paper.py
    status: completed
  - id: batch-hook-default
    content: Point export_decoded_variables_evaluation_completion_function at time_bin_contrib default; update docs/callback keys with legacy aliases
    status: completed
  - id: across-session-loader
    content: Register and load fig5_time_bin_occupancy_contrib in AcrossSessionResults._new_process_csv_files
    status: completed
  - id: notebook-wire
    content: Update paper notebook Figure5 load path to prefer contrib CSVs, derive occupancy via aggregator, support heuristic filter before sum
    status: completed
isProject: false
---

# Fig5 time-bin occupancy contrib export

## Locked defaults
- Default export kind: `time_bin_contrib` with filename `(fig5_time_bin_occupancy_contrib)_tbin-{time_bin_size}.csv`.
- Legacy direct `(fig5_occupancy)` write remains available via `occupancy_export_kind='aggregated'`.
- **Completeness requirement:** everything currently produced from `(fig5_occupancy)` (4-decoder soft occupancy, measured, MAP `most_likely_positions_1D`, pre/post/all, laps/PBEs, xbin grid) must be **fully recomputable** from the new contrib CSV by post-hoc summation — no live pipeline required.
- Heuristic/shuffle scores are NOT baked in; export carries join keys so notebook `additional_filter_predicates` can join then filter **before** that summation.

## Data flow

```mermaid
flowchart LR
  pipeline[EpochComputations Pseudo2D per_time_bin]
  contrib[fig5_time_bin_occupancy_contrib CSV]
  join[join heuristic or shuffle cols]
  filt[additional_filter_predicates]
  agg["time_bin_contrib_df_to_occupancy_long_df"]
  nested[occupancy_long_df_to_session_nested_dicts]
  main[Figure5.main]
  pipeline --> contrib --> join --> filt --> agg --> nested --> main
```

`agg` emits the **same schema** as today's `(fig5_occupancy)` long DF (`source` in `{long_LR,long_RL,short_LR,short_RL,measured,most_likely_positions_1D}`, plus `pos_bin_idx`, `occupancy_seconds`, `occupancy_frac`, `xbin_center`, …). Existing loaders/plot cells keep working on derived frames.

## 1. Figure5 compute/export in [PhoDiba2023Paper.py](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py)

Add `compute_session_time_bin_occupancy_contrib_df_from_pipeline` next to existing `compute_session_occupancy_long_df_from_pipeline` (~L8577).

Reuse the same Pseudo2D `per_time_bin` / `nan_filled` lookup, measured-position helper, and `a_result.flatten()` → `timebins_p_x_given_n` `(n_pos, n_decoders, n_t)`. Emit **one row per time bin** (laps + PBEs) with:

- Session identity: `session_name`, `session_uid`, `format_name`, `animal`, `exper_name`, `t_delta`, `time_bin_size`, `n_pos`
- Epoch identity / join keys: `epoch_type` (`laps`/`PBEs`), `custom_replay_name` (from pipeline context when available), `parent_epoch_label` (from `parent_epoch_label` or `ripple_idx`/`lap_idx`), `t_bin_center`, `delta_aligned_start_t`, `pre_post_delta_category`
- Hard contrib: `binned_x_decoded_most_likely`, `most_likely_positions_1D`, `binned_x_meas`
- Soft 4-decoder contrib (required for legacy parity): JSON float lists of length `n_pos`, seconds already scaled by `time_bin_size`:
  - `soft_occ_long_LR_json`, `soft_occ_long_RL_json`, `soft_occ_short_LR_json`, `soft_occ_short_RL_json`
  - values = `timebins_p_x_given_n[:, d_idx, t] * time_bin_size` (same units as today's `occupancy_seconds`)
- Grid: `xbin_centers_json` (JSON list of floats; same per session)

Change `export_session_occupancy_csv` (~L8778):
- Add `occupancy_export_kind: str = 'time_bin_contrib'`
- Default writes contrib DF and `data_identifier_str='(fig5_time_bin_occupancy_contrib)_tbin-...'`
- `occupancy_export_kind='aggregated'` keeps current long occupancy CSV behavior
- Update `register_output_file` kind accordingly

Add converters (filterable → legacy-compatible):
- `time_bin_contrib_df_to_occupancy_long_df(contrib_df, filter_predicate=None)` — optional row mask, then sum soft vectors / histogram MAP / histogram measured into the **exact** `(fig5_occupancy)` long schema (including `pre-delta`/`post-delta`/`all` and `occupancy_frac`)
- `time_bin_contrib_df_to_session_nested_dicts(...)` — thin wrapper: contrib → occupancy long → existing `occupancy_long_df_to_session_nested_dicts`
- `xbin_centers_by_session_from_time_bin_contrib_df` — parse `xbin_centers_json` per session (same role as `xbin_centers_by_session_from_occupancy_df`)

Keep existing aggregated loaders for old collected_outputs files.

## 2. Batch hook in [batch_user_completion_helpers.py](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py)

Update `export_decoded_variables_evaluation_completion_function` (~L3211):
- Docstring filename to `(fig5_time_bin_occupancy_contrib)_tbin-...`
- Call `Figure5.export_session_occupancy_csv(..., occupancy_export_kind='time_bin_contrib')` (explicit)
- Rename callback keys to `fig5_time_bin_occupancy_contrib_csv_path` / `fig5_time_bin_occupancy_contrib_error`; also set legacy `fig5_occupancy_csv_path` / `fig5_occupancy_error` aliases to the same values so existing ReviewOfWork cells do not break immediately

## 3. Across-session loader in [AcrossSessionResults.py](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/AcrossSessionResults.py)

In `_new_process_csv_files` (~L3754–3771, ~L3906):
- Add `fig5_time_bin_occupancy_contrib` slots beside `fig5_occupancy`
- Load with `time_key='t_bin_center'` (unlike aggregated `time_key=None`)
- Keep `fig5_occupancy` branch for older collected_outputs files

## 4. Paper notebook wire-up

In [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) Figure 5 load cells:
- Prefer `file_type == 'fig5_time_bin_occupancy_contrib'`
- Derive occupancy via `time_bin_contrib_df_to_occupancy_long_df` / nested-dict wrapper (unfiltered + heuristic-filtered configs)
- Existing `(fig5_occupancy)`-style plot cells consume the derived long DF / nested dicts unchanged
- Fall back to loading legacy `fig5_occupancy` CSVs when only those exist

## Out of scope
- Re-exporting historical collected_outputs (old aggregated files remain loadable)
- Embedding heuristic score columns in the CSV
- Changing Figure5 mosaic plotting API
