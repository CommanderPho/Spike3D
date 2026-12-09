---
name: PBE epoch underlabels
overview: Add two small vertical text labels (start_t and epoch ID) under each PBE column on the main concat, spatial cut-out, and dual-cmap exports, placed side-by-side with the pair centered under the column.
todos:
  - id: helper-underlabels
    content: Add SpatialSubsequenceExtraction._draw_epoch_underlabels and call from save_outcome_concat_png + save_full_timeline_dual_cmap_png
    status: completed
  - id: main-concat-underlabels
    content: Draw vertical start_t + epoch-ID pair under each PBE on ax_occ in _subfn_render_event_chunk_figure; bump bottom margin
    status: completed
isProject: false
---

# Per-PBE start_t + epoch-ID underlabels

## Scope

Apply to all of:
- Main `*_pbe_4decoder_pseudo2D_concat.png` in [`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py)
- Cut-out `*_spatial_subsequences.png` via `save_outcome_concat_png`
- Dual-cmap `*_spatial_subsequences_dual_cmap.png` and `*_posterior_flow_trajectories_dual_cmap.png` via `save_full_timeline_dual_cmap_png`

in [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py).

## Label geometry (locked)

For each PBE/epoch column with display span `[x0, x1]`:
- Column center `mid = 0.5 * (x0 + x1)`
- Two **vertical** texts (`rotation=90`), placed **side-by-side along x** with a small half-gap `dx` (~0.35 display bins, clamped so both stay inside the column when wide enough)
- Left text: `start_t` formatted as `{t:.1f}` (seconds); right text: epoch ID as integer
- Pair midpoint = column center
- Anchor just under the bottom axes (`va='top'`, `clip_on=False`, fontsize ~5–5.5)

```mermaid
flowchart LR
  col["PBE column x0..x1"]
  mid["mid = 0.5*(x0+x1)"]
  startLab["vertical start_t at mid-dx"]
  idLab["vertical epoch_id at mid+dx"]
  col --> mid --> startLab
  mid --> idLab
```

## Shared helper (spatial / dual-cmap)

Add `SpatialSubsequenceExtraction._draw_epoch_underlabels(ax, epoch_col0s, epoch_col1s, epoch_starts, epoch_ids, col0, col1, ...)`:
- Only draw epochs intersecting the current chunk `[col0, col1)`
- Local x = absolute col − `col0` (same coord system as imshow)
- Call from bottom axes in both `save_outcome_concat_png` and `save_full_timeline_dual_cmap_png` after heatmaps; bump bottom margin slightly so rotated labels clear the xlabel (or shorten/replace the generic xlabel with more bottom pad)

Both exporters already track `included_epoch_col0/col1`, starts, and idxs — reuse those lists.

## Main concat

In `_subfn_render_event_chunk_figure` (after occupancy panel setup, ~6809):
- Add `_subfn_draw_pbe_epoch_underlabels(ax_occ, event_i0, event_i1)`
- Per `ei` in chunk: `mid_x = 0.5*(display_x0s[ei]+display_x1s[ei])`, `start_t = pbe_epochs_df['start'].iloc[ei]`, epoch ID = `ei` (same index used as decode/label order)
- Increase GridSpec `bottom` a little (e.g. `0.048` → `~0.078`) so labels sit under `ax_occ` without clipping; keep existing xlabel on first chunk

## Defaults

- Order: `start_t` left, epoch ID right
- No labels in gaps between PBEs
- Skip an epoch if `start_t` is non-finite (still draw ID if present)
- No change to Δt bar logic
