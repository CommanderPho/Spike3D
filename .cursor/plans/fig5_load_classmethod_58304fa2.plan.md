---
name: Fig5 load classmethod
overview: Move the Figure 5 contrib CSV load + strict `is_heuristic_passing` join pipeline from notebook cells 513–514 into one `Figure5` classmethod, then collapse those cells into a short call that keeps the same outputs.
todos:
  - id: add-classmethod
    content: Add Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds after load_time_bin_occupancy_contrib_csvs_to_session_nested_dicts with notebook logic moved into nested _subfn helpers
    status: pending
  - id: thin-notebook
    content: Collapse notebook cells 513–514 into one short Figure5 call; keep active_fig5_export_folder_temp alias; drop redundant mkdir
    status: pending
isProject: false
---

# Refactor Figure 5 load/filter into `Figure5` classmethod

## Target

Move the notebook pipeline currently split across **cells 513–514** under `### 2026-11-12 - New Figure 5…` (filter `most_recent_parsed_csv_files_df` → load contrib CSVs → fill `custom_replay_name` → strict PBE heuristic join → nested dicts / occupancy long DF) into [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) on `Figure5`, placed immediately after the existing thin loader at [`load_time_bin_occupancy_contrib_csvs_to_session_nested_dicts`](pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py:9218-9225).

Do **not** put export-folder `mkdir` in the classmethod. Cell 301 / `Figure5.main` already create parents; keep only `active_fig5_export_folder_temp = fig5_export_folder_temp` in the thinned notebook cell if downstream still uses that name.

## New classmethod

```python
@classmethod
def load_fig5_time_bin_occupancy_contrib_decoded_seconds(cls, most_recent_parsed_csv_files_df: pd.DataFrame, all_sessions_ripple_time_bin_df: pd.DataFrame, additional_filter_predicates: Dict[str, Callable], time_bin_size: float, file_type: str = 'fig5_time_bin_occupancy_contrib', pbe_context: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Dict[str, Dict[str, Dict[str, Any]]]], Dict[str, Dict[str, Dict[str, NDArray]]], pd.DataFrame, Dict[str, NDArray], pd.DataFrame, pd.DataFrame]:
```

Return order (matches current notebook outputs + display cells that still reference contrib frames):

1. `decoded_seconds_by_session_dict` — keys `'all'`, `'heuristic-filtered'`
2. `measured_seconds_by_session` — from the unfiltered (`'all'`) path
3. `fig5_occ_df` — unfiltered long occupancy
4. `xbin_centers_by_session`
5. `fig5_contrib_df` — full concatenated contrib
6. `fig5_contrib_heuristic_df` — laps unchanged + heuristic-passing PBEs

Default `pbe_context` = `{'decoder_identifier': 'pseudo2D', 'known_named_decoding_epochs_type': 'pbe', 'masked_time_bin_fill_type': 'nan_filled', 'data_grain': 'per_time_bin', 'trained_compute_epochs': 'laps'}`.

## Behavior (literal move of notebook logic)

Keep the current cell’s assert/join contract verbatim inside nested `_subfn_*` helpers:

- Filter files_df by `file_type` and `decoding_time_bin_size_str` / float string variants
- Load each CSV; fill blank `custom_replay_name` from filename-parsed column; assert non-blank matches
- Require contrib identity/context columns; split laps vs PBEs; copy laps through unchanged
- Require `additional_filter_predicates['is_heuristic_passing']` and parent-epoch heuristic cols on `all_sessions_ripple_time_bin_df`
- Constrain ripple time bins by available `pbe_context` keys + `np.isclose(time_bin_size, …)`
- Coerce join-key dtypes; join on `session_name`, `custom_replay_name`, `time_bin_size`, `parent_epoch_label`, `sub_epoch_time_bin_index`
- Assert every PBE contrib row has a ripple partner (`validate='one_to_one'`); keep only heuristic-passing PBE keys
- Call existing `xbin_centers_by_session_from_time_bin_contrib_df`, `time_bin_contrib_df_to_session_nested_dicts`, `time_bin_contrib_df_to_occupancy_long_df`
- Keep diagnostic prints

Do not rewrite the heuristic algorithm. Do not fold this into the older path-only `load_time_bin_occupancy_contrib_csvs_to_session_nested_dicts` (that remains the simple no-join helper).

## Notebook thin-out

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), collapse **cells 513 and 514** into one thin cell:

```python
## For Figure 5 — batch *(fig5_time_bin_occupancy_contrib)_tbin-*.csv only
## INPUTS: most_recent_parsed_csv_files_df, all_sessions_ripple_time_bin_df, additional_filter_predicates
from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import Figure5, MostLikelyDecoderDataframeAccessor

time_bin_size: float = 0.075  # 75ms

decoded_seconds_by_session_dict, measured_seconds_by_session, _fig5_occ_df, _xbin_centers_by_session, _fig5_contrib_df, _fig5_contrib_heuristic_df = Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds(
    most_recent_parsed_csv_files_df, all_sessions_ripple_time_bin_df, additional_filter_predicates, time_bin_size=time_bin_size,
)
decoded_seconds_by_session = decoded_seconds_by_session_dict['all']
## OUTPUTS: decoded_seconds_by_session, measured_seconds_by_session, decoded_seconds_by_session_dict, _fig5_occ_df, _xbin_centers_by_session, _fig5_contrib_df, _fig5_contrib_heuristic_df

active_fig5_export_folder_temp = fig5_export_folder_temp
```

Downstream plot cells 524–525 already call `Figure5.merge_heuristic_replays_into_occupancy_dict` / `aggregate_*` / `main` and stay unchanged. Debug inspect cells that referenced join-only locals (`_pbe_contrib`, `_matched`, …) can derive from `_fig5_contrib_df` / `_fig5_contrib_heuristic_df` if still needed; do not keep those join locals as required API.

## Style constraints

- Single-line `def` when ≤400 chars; otherwise group kwargs by purpose (files/filter vs join/context)
- Two blank lines between class methods
- Close every `for` with `## END for ...`
- Preserve user comments that still apply
- Minimal edit: add one method; do not reformat neighboring methods
