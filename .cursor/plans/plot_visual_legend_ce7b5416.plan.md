---
name: Plot visual legend
overview: Add a proxy-artist visual legend into the unused right-column label axes of the step-by-step partitioning figure, documenting every decorative element (intrusions, splits, direction changes, labels, etc.).
todos:
  - id: add-legend-helper
    content: Add _draw_partition_plot_legend helper with proxy artists matching plot styles
    status: completed
  - id: wire-right-column
    content: Call legend on ax_label_ungrouped_seq; hide ax_label_grouped_seq; keep length summary on bottom
    status: completed
  - id: verify-tabbed-figure
    content: Confirm via notebook/tabbed figure that empty frames are gone and legend is readable
    status: completed
isProject: false
---

# Add visual legend to subsequence partition plots

## Context

The tabbed example figure uses a 3×2 mosaic from [`plot_all_tabbled_figure`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py): left column = three partition stages; right column = label axes. Only `ax_label_merged_grouped_seq` is used (longest-seq length text). The top/middle right axes stay empty framed boxes.

Visual styles already live in `_debug_plot_time_bins_multiple` (~1727–1736):

- **Grey dashed vlines** — time bin edges
- **Black solid vlines** — subsequence split boundaries
- **Yellow dotted vlines** — direction changes
- **Red shaded spans** — intrusion bins (`is_intrusion`)
- **Colored hlines** — decoded position per bin (subsequence color)
- **Outlined integers** — subsequence-relative bin index
- **Triangle markers** — main-sequence positions
- **Grey arrows + `±Δ` text** — position change between adjacent bins

## Approach

Reuse the unused right-column axes for a proxy-artist legend drawn once per figure inside `_plot_step_by_step_subsequence_partition_process` (non–debug-step path used by `plot_all_tabbled_figure`).

```mermaid
flowchart LR
  leftCol["Left: 3 stage plots"] --> rightTop["ax_label_ungrouped_seq: visual legend"]
  leftCol --> rightMid["ax_label_grouped_seq: axis off"]
  leftCol --> rightBot["ax_label_merged_grouped_seq: length summary"]
```

## Implementation

**File:** [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py)

1. **Add a small helper** on `SubsequencesPartitioningResult` (e.g. `_draw_partition_plot_legend(ax)`) that:
   - Turns the axis off
   - Builds `matplotlib.lines.Line2D` / `Patch` / `PathCollection` proxies matching the real styles above
   - Calls `ax.legend(handles, labels, loc='upper left', frameon=False, fontsize=8, handlelength=2.5)` (or `fig.legend` anchored to that axis)
   - Labels (concise):
     - Position hline → "Decoded position (per time bin)"
     - Bin index text → "Subsequence-relative bin index"
     - Grey dashed line → "Time bin edges"
     - Black solid line → "Subsequence split boundary"
     - Yellow dotted line → "Direction change"
     - Red Patch → "Intrusion time bin"
     - Triangle marker → "Main sequence positions"
     - Arrow / signed text → "Position Δ between bins"

2. **Wire it in** `_plot_step_by_step_subsequence_partition_process` (else branch ~2286–2298):
   - Call the helper on `ax_dict["ax_label_ungrouped_seq"]`
   - `ax_dict["ax_label_grouped_seq"].axis("off")` so the middle empty frame disappears
   - Keep existing longest-seq text on `ax_label_merged_grouped_seq`
   - Expand `label_ax_names` in the non-debug path (or explicitly turn off all three right axes before filling legend/summary) so framed empty boxes never remain

3. **Scope:** Only the 6-axis / tabbed mosaic path. Debug-step-intermediate single-column layouts keep their existing single label axis + length summary (no mosaic change).

## Verify

Re-run the notebook cell that calls `SubsequenceDetectionSamples.plot_all_tabbled_figure(...)` and confirm each tab shows the legend on the top-right, no empty framed axes, and the length summary still on the bottom-right.