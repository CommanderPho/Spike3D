---
name: Epoch browser find_nearest_time
overview: Replace SpatialSubsequencePosthocExplorer H5 epoch indexing with the Nov 9 find_nearest_time + assert pattern (no ordinal fallback), keeping the existing PosteriorExporting load/plot path for float posteriors.
todos:
  - id: rewrite-resolve
    content: Rewrite resolve_h5_epoch_idx_by_start_t to use find_nearest_time + assert |dt|<=0.01
    status: completed
  - id: kill-ordinal-fallback
    content: Remove ordinal epoch_idx fallback from extract_epoch_posteriors_from_h5_dict when target_start_t is set
    status: completed
  - id: wire-browser
    content: Update build_epoch_browser_widget _render_epoch diagnostics and fail-closed behavior
    status: completed
isProject: false
---

# Epoch browser: Nov 9 find_nearest_time indexing

## Problem
[`build_epoch_browser_widget`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py) still indexes H5 via a homemade nearest-start helper that **falls back to CSV ordinal `epoch_idx`** when the time match fails. That is the same class of bug as Nov 9 and silently shows the wrong posterior.

The known-good path is [`PosteriorPlottingDatasource.get_posterior_data`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Pho2D/data_exporting.py):
- `find_nearest_time(epoch_starts, target_time=start_t, max_allowed_deviation=None)`
- then **assert** `|matched_time_difference| <= 0.01`
- **no** ordinal fallback when `start_t` is provided

Keep loading float posteriors via `PosteriorExporting.load_decoded_posteriors_from_HDF5` (needed for overlay + edges). Do not rewire the whole browser onto `PosteriorPlottingDatasource` grey-image hover inventory.

```mermaid
flowchart LR
  CSV["CSV parent_epoch_start / start_t"] --> ResolveStart
  ResolveStart --> FindNearest["find_nearest_time on H5 epoch_starts"]
  FindNearest --> Assert["assert abs dt <= 0.01"]
  Assert --> Extract["extract p_x_given_n at h5_idx"]
  Extract --> Plot["plot_parent_pbe_with_overlays"]
```

## Changes (one file)
[`PendingNotebookCode.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py) — `SpatialSubsequencePosthocExplorer`

1. **Rewrite `resolve_h5_epoch_idx_by_start_t`**
   - Build `epoch_starts` from first decoder’s `time_bin_edges[i][0]` (same source as today).
   - Match with `find_nearest_time` on a sorted DataFrame `{'start': starts}` (DF path sorts; safer than raw NDArray searchsorted).
   - Call with `max_allowed_deviation=None`, then assert `|matched_time_difference| <= start_tol_sec` (default `0.01`), mirroring Nov 9.
   - Return `(h5_epoch_idx, closest_time, matched_time_difference)` so the browser can print diagnostics.

2. **Tighten `extract_epoch_posteriors_from_h5_dict`**
   - When `target_start_t` is provided: resolve via the new helper only; **remove ordinal fallback**.
   - On assert/miss: re-raise or return empty posteriors (do not use CSV `epoch_idx`).
   - When `target_start_t` is None: keep ordinal `epoch_idx` for non-browser callers only.

3. **Update `_render_epoch` in `build_epoch_browser_widget`**
   - Always resolve `target_start_t` first; if missing, print clear error and skip H5 plot (table-only).
   - Print Nov 9-style match info: `h5_epoch_idx`, `matched_start`, `dt`, `csv epoch_idx`.
   - Existing `try/except` catches assert failures and shows `WARN` instead of plotting a wrong epoch.

Notebook cell [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) stays unchanged — re-run after reload.

## Done when
Selecting a CSV `epoch_idx` prints a time-matched `h5_epoch_idx` (often ≠ CSV index) with `|dt| ≤ 0.01`, and heatmaps match the dual-cmap / steps figure for that event. No silent ordinal fallback.