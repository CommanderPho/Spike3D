---
name: PF SVG export style
overview: Wire export-time styling so directional merged pseudo2D PF SVGs use a solid heatmap background, show only the aclu, and place that label to the left of each subplot axes—implemented mainly in the reload-safe export module.
todos:
  - id: forward-config
    content: Merge export style kwargs into figure_format_config in _display_directional_merged_pfs; skip title crush for left labels; pass brev_mode=NONE
    status: completed
  - id: style-applicator
    content: Add apply_pf_subplot_export_style in BinnedImageRenderingExport (left aclu label + solid ViewBox bg)
    status: completed
  - id: export-bg
    content: Pass solid background into export_pyqtgraph_plot; wire kwargs on export_directional_merged_pfs_placefield_svgs
    status: completed
isProject: false
---

# Pseudo2D PF export: solid bg + left aclu label

## Goal
When calling `export_directional_merged_pfs_placefield_svgs` (notebook cell), produced subplot SVGs should:
1. Have a **solid background** behind the heatmap/grid (default `#000000`, overridable)
2. Show **only the aclu** as the identity label (no shank/cluster/Hz)
3. Place that label **to the left of the axes** (not the crushed top title)

## Current behavior
- Titles are built in [`plot_placefields.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Pho2D/PyQtPlots/plot_placefields.py) via `_build_neuron_identity_label` with default `brev_mode=CONCISE` → `Cell 43-(shk …) - X.XX Hz`.
- `PlotStringBrevityModeEnum.NONE` already returns **aclu-only** (`NeuroPy/neuropy/core/neuron_identities.py`).
- Subplot titles use `PlotItem.setTitle(...)` (top). `_display_directional_merged_pfs` then nearly hides them (`titleLabel.setMaximumHeight(2)`).
- Axes are hidden in `_add_bin_ticks` (`showAxes(False)`).
- SVG export uses transparent background in `export_pyqtgraph_plot` unless overridden.

## Approach (reload-safe first)
Keep heavy logic out of `BasicBinnedImageRenderingWindow` (Qt `QMainWindow`). Style after window creation, before export, in [`BinnedImageRenderingExport.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/BinnedImageRenderingExport.py).

```mermaid
flowchart LR
  exportFn[export_directional_merged_pfs_placefield_svgs]
  displayFn[_display_directional_merged_pfs]
  styleFn[apply_pf_subplot_export_style]
  writeFn[export_binned_image_rendering_window]
  exportFn --> displayFn
  displayFn --> styleFn
  styleFn --> writeFn
```

### 1. Forward style kwargs into display
In [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) `_display_directional_merged_pfs`:
- Merge kwargs into `figure_format_config` (today it only sets `scrollability_mode`).
- When `title_position='left'` (or export style flag), **skip** the title-height crushing loop (or leave titles empty for post-style).
- Pass through `brev_mode=PlotStringBrevityModeEnum.NONE` from export defaults so constructed titles/names are already aclu-only.

### 2. Aclu-only labels at source
`display_all_pf_2D_pyqtgraph_binned_image_rendering` already reads `figure_format_config['brev_mode']`. Export path will pass `PlotStringBrevityModeEnum.NONE` so `final_title_str` is just the aclu integer string and Hz is omitted.

### 3. Post-style applicator (new, in `BinnedImageRenderingExport.py`)
Add `apply_pf_subplot_export_style(binned_window, *, background_color='#000000', title_position='left')` that for each subplot `PlotItem`:
- Clears top title (`setTitle('')` / hide title row)
- Parses aclu from existing title/name (fallback if brev_mode wasn’t applied)
- If `title_position='left'`: show left axis, set label to aclu string, hide tick values (`setTicks([])` / `showValues=False`), keep bottom/right/top axes off
- Sets solid ViewBox background via `getViewBox().setBackgroundColor(...)`
- Optionally ensures ImageItem/plot widget background matches so NaN cells don’t look “empty holes” against transparent SVG

### 4. Export with opaque background
In `export_binned_image_rendering_window`, pass `background=background_color` into `export_pyqtgraph_plot` (instead of the default clear color) when a solid background is requested.

### 5. Public API on export function
Extend `export_directional_merged_pfs_placefield_svgs(...)` with:
- `background_color: str = '#000000'`
- `title_position: str = 'left'`  # `'left'` | `'top'`
- `brev_mode` defaulting to `PlotStringBrevityModeEnum.NONE` for this export path

Thin wrappers already late-import this module, so notebook reload stays:
```python
importlib.reload(...BinnedImageRenderingExport)
```

## Notebook usage after change
```python
from pyphoplacecellanalysis.GUI.PyQtPlot.BinnedImageRenderingExport import export_directional_merged_pfs_placefield_svgs

export_paths = export_directional_merged_pfs_placefield_svgs(
    curr_active_pipeline,
    shared_output_file_prefix=Path('.../pseudo2D_pfs/pseudo2D_pfs').resolve(),
    plot_all_directions=True,
    export_individual_subplots=True,
    background_color='#000000',
    title_position='left',
)
```

## Files to touch
- [`BinnedImageRenderingExport.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/BinnedImageRenderingExport.py) — style applicator + kwargs + export background
- [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) — merge `figure_format_config` from kwargs; conditional title crush
- No structural edits to `BasicBinnedImageRenderingWindow` beyond what’s unavoidable
