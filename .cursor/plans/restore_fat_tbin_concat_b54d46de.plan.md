---
name: Restore FAT tbin concat
overview: Restore FAT-only stacking of multiple decoding time bins in the across-session loader, while keeping cutoff filtering and one most-recent FAT file per session, replay name, and time_bin_size.
todos:
  - id: restore-fat-concat
    content: Restore FAT allow_CONCAT_to_existing=True while keeping classic laps_time_bin_marginals skipped when FAT exists
    status: completed
  - id: guard-one-run-per-tbin
    content: Guard FAT concat so the same session/replay/time_bin_size is not appended twice, and pre-cutoff FAT files are never concatenated
    status: completed
  - id: reload-note
    content: Leave notebook files unchanged; after the loader fix, reload CSVs with FAT_df=None so the widget sees the stacked tbins
    status: completed
isProject: false
---

# Restore FAT multi-tbin concat

## Goal
Make the Fig. 4 / FAT load path keep every cutoff-eligible decoding tbin again (`0.016`, `0.025`, `0.075`, …), without bringing back old pre-cutoff FAT files or duplicate runs of the same session / replay / tbin.

## Current failure
[`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) loads FAT into `final_sessions_loaded_laps_time_bin_dict` with key `(session_name, custom_replay_name)` and `allow_CONCAT_to_existing=False`. Later tbin files overwrite earlier ones, so the widget only sees the last surviving tbin.

The 2025-09-03 concat fix (`allow_CONCAT_to_existing=True`) was turned off on 2026-11-13 in `93257af28` while FAT was made preferred over classic `laps_time_bin_marginals_df`.

## What already enforces cutoff and one-run-per-tbin
These stay as they are:

- [`find_most_recent_files`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) applies `cuttoff_date` first, then keeps the newest file per `(session, comparable custom_replay_name, file_type, decoding_time_bin_size_str)`.
- [`load_across_sessions_exported_files`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) loads `most_recent_parsed_csv_files_df`, not the full archive.
- [`_new_process_csv_files`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) skips any remaining row with `export_datetime < cuttoff_date`.
- Classic `laps_time_bin_marginals_df` is still skipped when a FAT file exists for that session/replay, so concat will not mix FAT with classic marginals.

## Code change
In [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py):

1. Restore FAT concat:
   - Change the FAT branch back to `allow_CONCAT_to_existing=True`.
   - Keep the Nov 13 “prefer FAT alone” skip for classic laps time-bin marginals.

2. Make FAT concat tbin-safe, not a blind stack:
   - Before concatenating a new FAT dataframe onto an existing `(session, replay)` entry, compare `time_bin_size` values.
   - If the incoming tbin is already present, keep the existing rows for that tbin and do not append a second copy.
   - If the incoming tbin is new, concat it.
   - This preserves one run per session / `custom_replay_name` / `time_bin_size` even if two same-tbin FAT files ever reach the loader.

3. Keep cutoff as a hard gate for concat:
   - Do not concat any FAT file whose `export_datetime < cuttoff_date`.
   - The existing skip in `_new_process_csv_files` already does this; the FAT branch should rely on that and not load pre-cutoff files into the concat sink.

No batch/GL export changes. The 2026-12-22 FAT CSVs already store the correct per-file `time_bin_size`.

## After the loader change
Reload in the paper notebook, in this order:

1. `load_across_sessions_exported_files(..., cuttoff_date=cuttoff_date)`
2. `FAT_df = None`, then rerun the FAT init cell so it does not reuse a stale in-memory table
3. Rerun the FAT split that rebuilds `all_sessions_ripple_time_bin_df`
4. Rerun the Fig. 4 `DataFrameFilter` cell

Expected check: `FAT_df['time_bin_size'].unique()` and the widget Time Bin Size list include the cutoff-eligible decoding tbins, with one most-recent FAT export per session/replay/tbin.

Do not edit the notebooks unless you ask for that separately.