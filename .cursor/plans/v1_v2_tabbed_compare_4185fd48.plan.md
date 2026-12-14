---
name: V1 V2 tabbed compare
overview: Replace the epoch-354 CustomMplMultiTab partition diagnostic with a per-decoder side-by-side Spatial V1 (left) vs V2 (right) stage mosaic, driven by two `extract_spatial_subsequences(..., return_debug=True)` calls in the existing notebook cells.
todos:
  - id: dual-extract-data-cell
    content: Update notebook data cell to always bind posteriors and dual-extract dbg_v1/dbg_v2
    status: completed
  - id: side-by-side-plot-cell
    content: Replace plot cell mosaic + drawing with V1 left / V2 right 3-stage panels for all decoder tabs
    status: completed
isProject: false
---

# Side-by-side Spatial V1 vs V2 tabbed figure

## Goal

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), replace the current `SubsequencesPartitioningResult` 3-row partition UI with a **full Spatial** comparison: **left = `algorithm='v1'`**, **right = `algorithm='v2'`**, still one tab per decoder for epoch 354.

## Why not reuse the current plotter

- `_plot_step_by_step_subsequence_partition_process` is the MAP partition diagnostic (legacy vs non-legacy rules), not Spatial V1/V2.
- Spatial V1 still uses legacy `SubsequencesPartitioningResult` internally; full Spatial V2 does not.
- `save_steps_png` / `save_v1_v2_comparison_dual_cmap_png` always create their own figures and cannot fill `TabbedMatplotlibFigures` axes.

## Approach (notebook-only)

Edit the **data cell** (~722) and **plot cell** (~724) only. No library helper unless a second caller appears later.

### 1. Data cell — dual extract

Resolve posteriors once (browser `_dbg` or H5), then always bind:

- `posterior_by_decoder`, `time_bin_edges`, `x_edges_by_decoder`
- `parent_start` / `parent_stop`

Run both algorithms with shared params (strip any `algorithm` from kwargs; pass explicitly):

```python
base = {k: v for k, v in dict(SpatialSubsequenceExtraction.DEFAULT_SUBSEQUENCE_PARAMS).items() if k != 'algorithm'}
v1_df, dbg_v1 = SpatialSubsequenceExtraction.extract_spatial_subsequences(..., return_debug=True, algorithm='v1', **base)
v2_df, dbg_v2 = SpatialSubsequenceExtraction.extract_spatial_subsequences(..., return_debug=True, algorithm='v2', **base)
```

Keep `raw_map_by_decoder` / `decoder_names` for tab construction (`dbg_v1['raw_map_by_decoder']` matches v2 raw MAP).

### 2. Plot cell — left/right stage mosaic

Replace the 3×2 partition mosaic with a **3×2 algorithm mosaic** (same stage language as the V2 map-step schematic):

```python
mosaic = [
    ["v1_raw",   "v2_raw"],    # posterior + raw MAP
    ["v1_gated", "v2_gated"],  # after PLI (+ v2 evidence/flick); grey washes
    ["v1_kept",  "v2_kept"],   # kept members / run boundaries
]
gridspec_kw = dict(width_ratios=[1, 1], wspace=0.12, hspace=0.18)
```

Tab keys stay `f'{session_name}|e{epoch_idx}|{dec}'`.

Per decoder tab, draw from `dbg_v1` / `dbg_v2` using existing helpers:

- Posterior heatmap + MAP via `SubsequencesPartitioningResult._debug_plot_time_bins_multiple(..., ax=..., defer_show=True)` (same styling as `plot_heuristic_v2_map_step_figure`)
- Gate washes from `reason_by_decoder` / `stationary_by_decoder` / `flick_by_decoder` (reuse `BIN_REASON_COLOR_DICT` / Explorer wash conventions: gated bins stay greyed; stage-excluded bins get subtle red-outline then drop later)
- Kept row from v1/v2 run membership (`v*_df` rows for that decoder, or `dbg_v2['runs']` for V2)

Column titles: `V1` / `V2`. Drop `init_from_positions_list` + `_plot_step_by_step_subsequence_partition_process`.

Restore the loop over all `axs_dict` tabs (currently only `long_RL` is plotted).

```mermaid
flowchart LR
  posteriors[Epoch posteriors] --> extractV1["extract algorithm=v1"]
  posteriors --> extractV2["extract algorithm=v2"]
  extractV1 --> dbgV1[dbg_v1]
  extractV2 --> dbgV2[dbg_v2]
  dbgV1 --> leftCol[Left column stages]
  dbgV2 --> rightCol[Right column stages]
  leftCol --> tabs[TabbedMatplotlibFigures per decoder]
  rightCol --> tabs
```

## Out of scope

- No changes to `save_steps_png` / dual-cmap exporters
- No new classmethod unless the notebook cell becomes unwieldy after a first pass
- No partition legacy/non-legacy compare (option 1)
