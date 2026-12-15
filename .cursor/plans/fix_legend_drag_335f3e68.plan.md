---
name: Fix legend drag
overview: "Legend vanish-on-drag is a coordinate-space bug in CanvasHost: display-pixel anchors from `get_bbox_to_anchor()` are written back via `set_bbox_to_anchor()` as parent-normalized fractions, flinging the legend far off-canvas. Fix read/write to use consistent parent-fraction coords and parent-sized pixel deltas."
todos:
  - id: fix-legend-frac-helpers
    content: "Add CanvasHost helpers: parent transform, loc corner, legend anchor in parent fraction"
    status: completed
  - id: fix-read-apply-legend
    content: Wire _read_pos / _apply_drag_delta to parent-fraction coords and parent-sized deltas
    status: completed
isProject: false
---

# Fix legend disappearing on drag

## Root cause

In [`canvas_host.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\canvas_host.py), legend drag does this:

1. `_read_pos` calls `legend.get_bbox_to_anchor()` and takes `.x0` / `.y0`.
2. For a default (loc-only) legend, matplotlib returns the **parent axes bbox in display pixels** (e.g. ~`(80, 50)`), not axes fraction.
3. `_apply_drag_delta` then calls `set_bbox_to_anchor((x0 + dxf, y0 + dyf))`, which interprets those numbers as **parent-normalized coordinates** (~0–1). Values like `(80, 50)` place the legend tens of thousands of pixels off-canvas — it looks like it vanished.
4. Secondary issue: pixel deltas are scaled by **figure** size, but `set_bbox_to_anchor` defaults to **parent** (axes) normalized space.

`SetPosition` in [`ops.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\ops.py) already replays via `set_bbox_to_anchor`; once drag records correct fractions, undo/export stay correct. No API change needed there.

```mermaid
flowchart LR
  pick[Pick legend] --> read["_read_pos: display px"]
  read --> motion["_apply_drag_delta"]
  motion --> set["set_bbox_to_anchor as fraction"]
  set --> gone[Legend off-canvas]
```

## Fix (minimal, in `CanvasHost` only)

Edit [`gui/canvas_host.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\canvas_host.py):

1. **Add nested helpers** on the drag path (keep them local to the class as private methods, not module top-level):
   - `_legend_parent_transform(leg)` → `(parent, transAxes|transFigure)` for axes vs figure legends.
   - `_legend_anchor_frac(leg)` → `(x, y)` in parent-normalized coords:
     - If `leg._bbox_to_anchor` is set and has unit `_bbox`, read `(x0, y0)` from that unit bbox.
     - Else derive the current attachment point from `get_window_extent` + the legend’s `loc` corner (so the first `set_bbox_to_anchor` does not jump), then invert through the parent transform.
   - `_loc_corner_frac(leg)` → `(ox, oy)` in `{0, 0.5, 1}` for which corner of the legend box attaches to the anchor (covers coded locs; float-tuple `_loc` uses lower-left `(0, 0)`).

2. **`_read_pos` for `Legend`**: return `_legend_anchor_frac(artist)` instead of raw `get_bbox_to_anchor().x0/.y0`.

3. **`_apply_drag_delta` for `Legend`**:
   - Scale `dx_px` / `dy_px` by **parent** `bbox.width` / `bbox.height` (not figure).
   - `set_bbox_to_anchor((x0 + dx, y0 + dy))` using the fraction start from `_drag_start_pos`.
   - Leave `loc` unchanged so the same corner stays glued to the anchor.

Nudge and release already go through `_read_pos` / `_apply_drag_delta`, so they inherit the fix; recorded `SetPosition` values become real parent fractions and replay correctly.

## Out of scope

- Property-panel loc/bbox editors, fig.legends pick enablement, selection highlight for legends — separate polish, not required to stop disappearance.

## Verify after implement (only if you ask)

Open the example notebook figure, drag an axes legend: it should track the cursor and stay visible; undo/export should show `set_bbox_to_anchor` with ~0–1 values.