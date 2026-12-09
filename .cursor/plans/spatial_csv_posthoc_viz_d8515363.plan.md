---
name: spatial CSV posthoc viz
overview: Add a collected_outputs loader for GL `(spatial_subsequences_df)` CSVs and a notebook interactive explorer (table + Plotly filters + optional HDF5 posterior overlay) in the paper archive notebook, placed after the existing 1D PLI section.
todos:
  - id: loader
    content: Add parse_spatial_subsequences_filename + load_spatial_subsequences_csvs on AcrossSessionHelpers
    status: completed
  - id: explorer-helper
    content: Add SpatialSubsequencePosthocExplorer in PendingNotebookCode (summaries, overlays, steps)
    status: completed
  - id: notebook-section
    content: Insert post-hoc load + DataFrameFilter + epoch browser cells after PLI / before Figure S2
    status: completed
  - id: loader-test
    content: Unit test fake spatial CSV discovery/load for preferred_tbin
    status: completed
isProject: false
---

# Post-hoc spatial subsequence CSV explorer

## Goal

After GL batch writes `(spatial_subsequences_df)_tbin-*.csv` into `collected_outputs`, load the latest preferred-tbin file per session and explore joint subsequences interactively in [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb).

CSV schema (15 cols) from `SpatialSubsequenceExtraction.SPATIAL_SUBSEQUENCE_COLUMNS`: `epoch_idx`, parent times, `joint_subsequence_idx`, `decoder_name`, `direction`, `start_t`/`end_t`, bins, distances/coverage, `n_decoders_in_joint`.

## Approach

```mermaid
flowchart LR
  csv["collected_outputs spatial_subsequences_df CSVs"]
  load["AcrossSessionHelpers.load_spatial_subsequences_csvs"]
  df["all_sessions_spatial_subsequences_df"]
  ui["Notebook DataFrameFilter plus epoch browser"]
  h5["optional decoded_posteriors H5"]
  plot["4-row posterior plus joint overlays / steps"]
  csv --> load --> df --> ui
  ui --> h5 --> plot
```

Reuse the existing PBE-epochs loader pattern in [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) (`load_PBE_epochs_from_subsequences_csvs` ~5561) rather than extending the bulk `load_across_sessions_exported_files` switch (still warns “not implemented” for these file types). Notebook UI follows Fig4/`DataFrameFilter` and the PLI H5 cells (~686–695).

## Library changes (`pyPhoPlaceCellAnalysis`)

In [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) on `AcrossSessionHelpers`:

1. **`parse_spatial_subsequences_filename`** — same as `parse_PBE_epochs_from_subsequences_filename`, but match `(spatial_subsequences_df)`.
2. **`load_spatial_subsequences_csvs(collected_outputs_directory, preferred_tbin=0.025, cuttoff_date=None, debug_print=True)`**
   - Glob `*(spatial_subsequences_df)*.csv`
   - Prefer matching tbin per session; newest export datetime
   - `pd.read_csv(..., index_col=0)`; attach `session_name`, `custom_replay_name`, `decoding_time_bin_size`, `export_datetime`, `path`
   - Ensure numeric `start_t`/`end_t`; keep all 15 spatial columns
   - Dedupe on `['session_name','epoch_idx','joint_subsequence_idx','decoder_name','start_t','end_t']`
   - Return `(all_sessions_spatial_subsequences_df, selected_files_df)`

In [`PendingNotebookCode.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) add a small helper class (keeps notebook cells thin):

3. **`SpatialSubsequencePosthocExplorer`**
   - `plot_session_summaries(spatial_df)` — Plotly/matplotlib histograms: `n_decoders_in_joint`, `total_distance_traveled`, `track_coverage_score`, joint count per parent PBE
   - `plot_parent_pbe_with_overlays(session_name, epoch_idx, spatial_df, posterior_by_decoder, time_bin_edges, x_edges_by_decoder)` — 4-row `imshow`, shade each joint window from CSV rows, label direction / `n_decoders_in_joint`
   - `show_steps_for_epoch(...)` — call existing `SpatialSubsequenceExtraction.extract_spatial_subsequences(..., return_debug=True)` + `save_steps_png` (temp path or in-notebook figure) for the selected parent PBE when H5 posteriors are loaded
   - H5 wiring reuses `PosteriorExporting.load_decoded_posteriors_from_HDF5` / the same most-recent H5 discovery already used in the notebook PLI cells

Do **not** change batch export or GL completion function.

## Notebook section

Insert **after** the `# 2026-11-04 - Test PositionLikePosteriorScoring` block (~cell source at notebook line ~49252) and **before** `# Figure S2` (~49501):

- Markdown: `# 2026-12-08 - Post-hoc Spatial Subsequences from GL batch CSVs`
- Load cell: `AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, preferred_tbin=0.025, cuttoff_date=cuttoff_date)` using existing notebook vars
- Identity: split `session_name` → animal/exper via existing FAT/`across_session_identity` helper if available
- Interactive filter: `DataFrameFilter` on the concatenated spatial DF with checkbox columns for concurrency (`n_decoders_in_joint > 1`), direction, and numeric ranges; Plotly scatter of `delta_aligned` parent start (if `t_delta` join succeeds) vs coverage/distance
- Epoch browser cell: dropdowns `session_name` → `epoch_idx` → optional `joint_subsequence_idx`; display filtered table; if matching `(decoded_posteriors)_tbin-0.025.h5` exists for that session, load that epoch’s 4 1D posteriors and call `SpatialSubsequencePosthocExplorer.plot_parent_pbe_with_overlays` + `show_steps_for_epoch`
- Soft-fail if no spatial CSVs or no H5: show table/summaries only and print a clear message

## Tests

Add a small unit test next to existing subsequence loaders (or under `tests/`) that writes a fake `(spatial_subsequences_df)_tbin-0.025.csv` with the 15 columns + session filename stem, asserts `load_spatial_subsequences_csvs` returns one session and preserves columns.

## Out of scope

- Wiring `spatial_subsequences_df` into bulk `load_across_sessions_exported_files`
- Replacing Fig4 heuristic pink-strip / `is_in_passing_heuristic_subsequence` path
- Relying on batch PNGs as the interactive UI (CSV + optional H5 only)
