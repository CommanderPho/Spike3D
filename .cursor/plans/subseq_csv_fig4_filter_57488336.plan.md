---
name: Subseq CSV Fig4 filter
overview: Load local-batch `PBE_epochs_from_subsequences_df` CSVs from `K:/scratch/collected_outputs` into the archive notebook and register a time-bin overlap predicate for Figure 4-like `_perTimeBin` scatters, mirroring `is_heuristic_passing`.
todos:
  - id: helper-load-mask
    content: Add AcrossSessionHelpers load + interval-overlap mask helpers for PBE_epochs_from_subsequences_df CSVs (Apogee parse fallback)
    status: completed
  - id: notebook-wire
    content: Add archive-notebook cells to load CSVs, attach mask column, register is_in_passing_heuristic_subsequence on additional_filter_predicates / df_filter
    status: completed
  - id: fig4-use
    content: Wire predicate into Figure 4 / S8-style configs (checkbox + optional hard constraint or overlay panel)
    status: completed
isProject: false
---

# Load subsequence CSVs as Figure 4 time-bin predicate

## Context

[`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) already resolves `collected_outputs_directory` to `K:/scratch/collected_outputs`. Local Apogee batch already writes `*(PBE_epochs_from_subsequences_df)_tbin-*.csv` there (today: 1 Apogee `tbin-0.025`; also 14 GL sessions × `{0.015,0.025}`).

**No separate copy/move is required** unless a batch wrote elsewhere — then copy only those CSVs into that folder.

Do **not** rely on `load_across_sessions_exported_files` alone: `PBE_epochs_from_subsequences_df` is not in `_new_process_csv_files`, and Apogee filenames currently fail `parse_filename` (custom-replay embedded in the date prefix).

Use the **filtered** `PBE_epochs_from_subsequences_df` CSVs (not raw `ripple_heuristic_subsequences_df`) — these are the inclusion-passing intervals from [`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py).

## Locked approach

- Prefer decode tbin **0.025** (matches local Apogee export). If a session lacks 0.025, use that session’s most recent available subsequence CSV.
- Most-recent wins per `(session, tbin)`.
- Predicate keeps a **time bin** when its `[start, stop)` overlaps any passing subsequence `[start, stop)` for the same `session_name` (same overlap rule as `_subfn_bin_alphas_for_event`). Absolute session times, so Figure 4’s plotted `time_bin_size` (often `0.075`) can still be filtered by 0.025-derived intervals.
- Register as `additional_filter_predicates['is_in_passing_heuristic_subsequence']` beside existing `is_heuristic_passing` (parent-epoch score thresholds — different semantics).

```mermaid
flowchart LR
  batch[Local Apogee or GL batch] --> csvs["K:/scratch/.../*(PBE_epochs_from_subsequences_df)*"]
  csvs --> loader[Robust discover+parse+concat]
  loader --> intervals[per-session start/stop intervals]
  intervals --> maskCol["is_in_passing_heuristic_subsequence on ripple_time_bin_df"]
  maskCol --> pred[additional_filter_predicates]
  pred --> fig4[Figure 4 / S8 _perTimeBin]
```

## Implementation

### 1. Helper in `AcrossSessionResults.py` (next to existing merge helpers)

Add something like `AcrossSessionHelpers.load_PBE_epochs_from_subsequences_csvs` + `merge_subsequence_interval_mask_onto_ripple_time_bin_df`:

1. Glob `collected_outputs_directory / '*(PBE_epochs_from_subsequences_df)*.csv'`.
2. Parse with `parse_filename`; on failure (Apogee), regex-fallback for `kdiba_...` session + `_tbin-{float}` + export date prefix.
3. Keep most recent per `(session, decoding_time_bin_size_str)`; prefer `0.025`.
4. `pd.read_csv` each; attach `session_name`; dedupe intervals on `['session_name','start','stop']`.
5. For each row of `all_sessions_ripple_time_bin_df`, set boolean mask via interval overlap on `start`/`stop` (fallback: `t_bin_center ± time_bin_size/2`). Per-session sorted `searchsorted` for speed.

### 2. Notebook cells (Figure 4 section, near existing predicate setup ~cell 435)

After `all_sessions_ripple_time_bin_df` exists and before / with `additional_filter_predicates.update(...)`:

```python
all_sessions_ripple_time_bin_df, all_sessions_PBE_epochs_from_subsequences_df = AcrossSessionHelpers.merge_subsequence_interval_mask_onto_ripple_time_bin_df(
    collected_outputs_directory, all_sessions_ripple_time_bin_df, preferred_tbin=0.025)
additional_filter_predicates.update({
    'is_in_passing_heuristic_subsequence': lambda df: df['is_in_passing_heuristic_subsequence'].astype(bool),
})
# if df_filter exists: update predicates + _rebuild_predicate_widget(); leave unchecked by default
```

### 3. Figure 4 / S8 use

- Interactive: enable the new checkbox on `DataFrameFilter` for PBE time-bin plots.
- Publication: either append to `_perTimeBin` PBE `constraint_keys` (hard filter / Fig 4c-style) **or** add an overlay panel like S8b (`overlay_filter_panels` with the new key). Default first use: **checkbox + overlay**, do not change Figure 4’s default hard constraints (`is_long_duration`, `is_track_body`).

## Files

- [`AcrossSessionResults.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/AcrossSessionResults.py) — discover/load/mask helpers
- [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) — load + predicate registration cells near Figure 4

## Out of scope

- Fixing Apogee `BATCH_DATE_TO_USE` naming so `parse_filename` works natively (loader fallback is enough)
- Auto-including this file type in `_new_process_csv_files`
- Changing batch export thresholds or concat-figure masking
