---
name: Subsequence threshold controls
overview: Add an optional control panel on the spatial-subsequence epoch browser so PLI weights, the 0.55 position-like gate, similarity tolerance, and the heuristic split constraints can be retuned per epoch, and draw the existing heuristic-debugger inclusion/exclusion marks when debug_subsequence_params is on.
todos:
  - id: pli-kwargs
    content: Thread PLI weights, sigma, and noise threshold through extract_spatial_subsequences / save_steps_png from one shared default dict
    status: completed
  - id: bin-reasons
    content: Record per-bin inclusion reasons, sharpness/locality, and jump-split locations in the extract debug dict
    status: completed
  - id: debug-overlay
    content: Draw heuristic-debugger marks and a parameter strip on plot_parent_pbe_with_overlays when debug_subsequence_params is true
    status: completed
  - id: browser-controls
    content: Add the optional ipywidgets control panel to build_epoch_browser_widget and recompute the epoch from cached H5
    status: completed
  - id: notebook-call
    content: Pass both new kwargs from the open archive notebook cell
    status: completed
isProject: false
---

# Interactive subsequence threshold controls

The epoch browser in [`pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) (`SpatialSubsequencePosthocExplorer.build_epoch_browser_widget`, around `9172:9350`) currently paints CSV windows on the H5 posterior. The knobs that decide those windows are not on that path: they live in `SpatialSubsequenceExtraction.extract_spatial_subsequences` and `PositionLikePosteriorScoring.calculate_pli_1d_scores_stack`.

```2804:2820:pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py
def extract_spatial_subsequences(cls, posterior_by_decoder, x_edges_by_decoder, time_bin_edges,
    parent_epoch_start, parent_epoch_stop, epoch_idx=0,
    position_like_score_cutoff=None, same_thresh_cm=10.7, max_ignore_bins=2, max_jump_distance_cm=60.0,
    max_stationary_bins=4, min_moving_bins=3, max_bridge_bins=2, ...):
    # cutoff falls through to PositionLikePosteriorScoring.position_like_score_cutoff_1d == 0.55
    scored = pli_score_stack_fn(posterior, x_edges)  # weights stay at 0.4 / 0.6 inside the scorer
```

There is no `.add_overlay(...)` method. The tuned heuristic-debugger drawing is `SubsequencesPartitioningResult._debug_plot_time_bins_multiple` and `_draw_partition_plot_legend` in [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py) (`1699:2117`). Those artist settings get copied, not reinvented. Pseudo2D stays on the viridis + white-label contract already used by `plot_parent_pbe_with_overlays` (`pseudo2d_label_color='white'`, `fontsize=7.5`, `fontweight='bold'`, white band seams).

```mermaid
flowchart LR
  sliders[Param controls] --> extract[extract_spatial_subsequences]
  h5[Cached H5 epoch] --> extract
  extract --> rows[Recomputed decoder rows]
  extract --> reasons[Per-bin reason and jump marks]
  rows --> plot[plot_parent_pbe_with_overlays]
  reasons --> plot
  plot --> png[PNG in the epoch browser]
```

## Controls

Add `show_subsequence_param_controls: bool = False` to `build_epoch_browser_widget`. When true, an ipywidgets accordion sits under the session/epoch row. Sliders use `continuous_update=False` and `style={'description_width': '168px'}` so a drag releases once and the labels are not clipped. A one-line formula readout updates with the sliders: `0.40 × sharpness + 0.60 × locality`, plus a static meaning line for each knob. A Reset button restores the defaults below. Values are stored on `state['subsequence_params']`.

One shared default dict on `SpatialSubsequenceExtraction` (so the widget and the extractor cannot drift):

- PLI: `w_sharpness=0.4`, `w_locality=0.6` (independent; the readout shows the sum, it does not force them to 1), `position_like_score_cutoff=0.55`, `sigma_tolerated_track_length_percent=0.20` (locality length scale), `noise_threshold_percent=0.02`
- Similarity tolerance: `same_thresh_cm=10.7` — `|Δposition|` at or below this is “no change” (direction does not flip; stationary anchor). A finished run whose total travel is at or below this is dropped.
- Heuristic: `max_jump_distance_cm=60`, `max_ignore_bins=2` (max intrusion length that can be bridged), `max_stationary_bins=4`, `min_moving_bins=3`, `max_bridge_bins=2` (max NaN hole kept inside a segment, and max gap that still joins decoders into one joint subsequence)

`extract_spatial_subsequences` and `save_steps_png` gain the four PLI kwargs and forward them into `calculate_pli_1d_scores_stack` (that function already accepts them). Defaults match today’s behavior, so batch CSV export is unchanged. The existing steps checkbox calls `show_steps_for_epoch` with the same param dict, so the explainer cannot disagree with the overlay.

While controls or debug rendering are on, the highlighted windows are recomputed from the cached H5 epoch instead of the GL CSV. The preview still prints `CSV rows` vs `recomputed rows`. The joint dropdown still filters which kept runs are emphasized.

## Debug marks (`debug_subsequence_params: bool = True`)

Default true, as requested. Pass `False` to get today’s CSV-only overlay with no reason labels.

When true, `extract_spatial_subsequences(..., return_debug=True)` also returns, per decoder:

- `sharpness` and `locality` (already computed, currently discarded)
- a per-bin reason code, first failure wins: `pli` (score below the gate or non-finite MAP), `stat` (stuck within `same_thresh_cm` longer than `max_stationary_bins`), `short` (segment or `len_excluding_both` under `min_moving_bins`), `trv` (travel at or below `same_thresh_cm`), `intr` (bridged hole inside a kept run), `kept`
- jump-split locations and `Δcm` from the partition’s `exceeds_jump_distance` rows, mapped back to absolute time bins

`plot_parent_pbe_with_overlays` draws those only when the flag is set, on the 1D `gray_r` rows:

- One label per contiguous excluded run, not one label per bin (per-bin index labels were the unreadable case on the heuristic plots)
- Label text via `add_text_with_stroke`: black text, `strokewidth=1.5`, `stroke_alpha=0.8`, `font_size=7.5` for reason codes, `font_size=6` for `Δ` labels. Stroke is white on `gray_r` (the colored outline from the white-background heuristic plot disappears on this colormap)
- Washes at the tuned intrusion alpha: `facecolor='red', alpha=0.15` for `intr`; same alpha, distinct colors, for `pli` / `stat` / `short` / `trv`. Kept runs keep the existing joint `axvspan` at `alpha=0.22` and the `j{id} d{±} n{k}` label
- Jump splits: `color='yellow', linestyle=':', linewidth=2, zorder=22`, with the `Δ` label
- Bin edges stay the existing grey dashed `linewidth=0.5, alpha=0.6`
- A `frameon=False`, `fontsize=8` proxy legend in the style of `_draw_partition_plot_legend`, plus a `fontsize=7` parameter strip: the live formula, the gate, and each constraint with its one-line meaning
- Pseudo2D row is unchanged: viridis, white seams, white bold 7.5 pt band labels. No Blues/Reds dual map and no black debug codes on that row

## Notebook call

The open cell in [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) passes `show_subsequence_param_controls=True` and `debug_subsequence_params=True` into `build_epoch_browser_widget`. No other notebook cells change.
