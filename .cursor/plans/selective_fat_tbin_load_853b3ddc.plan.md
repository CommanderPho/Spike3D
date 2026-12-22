---
name: Selective FAT tbin load
overview: Add a loader option that reads only selected FAT CSV time bins, and set the paper notebook to load 25 ms and 75 ms FAT files so the stacked table stays usable.
todos:
  - id: loader-fat-tbin-filter
    content: Add enabled_fat_time_bin_sizes to load_across_sessions_exported_files and skip non-selected FAT CSVs before read/concat
    status: completed
  - id: notebook-enable-25-75
    content: Set enabled_fat_time_bin_sizes=[0.025, 0.075] in the archive notebook and pass it into the load call
    status: completed
isProject: false
---

# Selective FAT CSV time-bin loading

## Why
After restoring FAT concat, the archive notebook loads 16/25/75 ms together: 10,051,789 rows. The 16 ms files alone are 5,347,276 of those rows. Skipping unread FAT CSVs is the way to make the load and FAT-init cells usable again.

## Loader change
In [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py):

- Add `enabled_fat_time_bin_sizes: Optional[Sequence[float]] = None` to `load_across_sessions_exported_files(...)` and `_new_process_csv_files(...)`.
- `None` keeps current behavior: load every cutoff-eligible FAT tbin.
- When a list is given, skip FAT rows whose `decoding_time_bin_size_str` is not in that list. Compare with `np.isclose` after converting the filename tbin to float, so `'0.025'` and `0.025` match.
- Keep FAT concat, cutoff, and one-most-recent-file-per-session/replay/tbin unchanged.
- Do not filter non-FAT exports. Scores, shuffle, flickering, and Fig. 5 tables can still load their own tbins.

Skipped FAT files should be appended to `excluded_or_outdated_files_list` and, if `debug_print`, logged as skipped for the tbin filter.

## Notebook change
In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb):

- Next to `cuttoff_date`, add:
  - `enabled_fat_time_bin_sizes = [0.025, 0.075]`
- Pass it into the load call:
  - `load_across_sessions_exported_files(..., cuttoff_date=cuttoff_date, enabled_fat_time_bin_sizes=enabled_fat_time_bin_sizes, debug_print=True)`
- Update the FAT time-bin markdown note so it says FAT load is restricted to `enabled_fat_time_bin_sizes`.

Leave the FAT concat path in place so whichever tbins are enabled still stack. To include 16 ms later, add `0.016` to that list and reload.

## After the change
Rerun:

1. cutoff / enabled-tbin cell
2. `load_across_sessions_exported_files(...)`
3. FAT init
4. FAT split
5. Fig. 4 widget

Expected: `FAT_df['time_bin_size']` contains only `0.025` and `0.075`, and the widget Time Bin Size list matches that set.