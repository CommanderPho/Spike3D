---
name: Figure size lock
overview: Add a fit-to-window vs locked figure-size mode to mpl_figure_editor so explicit W×H×DPI edits stick, while keeping the current expand-to-fill behavior as the default.
todos:
  - id: canvas-size-mode
    content: Add QScrollArea + fit/locked size mode APIs on CanvasHost
    status: completed
  - id: props-lock-ui
    content: Property panel lock checkbox + auto-lock on figure size commit
    status: completed
  - id: main-toolbar
    content: Main window Lock figure size action synced with host/panel; re-sync after undo/redo
    status: completed
  - id: readme
    content: Document fit vs lock in README features
    status: completed
isProject: false
---

# Figure size lock / resize for mpl_figure_editor

## Problem

[`FigureCanvasQTAgg.resizeEvent`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\.venv\Lib\site-packages\matplotlib\backends\backend_qt.py) always does `figure.set_size_inches(widget_px / dpi)`. In [`CanvasHost`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\canvas_host.py) the canvas fills the central layout, so the figure tracks the editor window. The Properties **figure size** field already records [`SetFigureSize`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\ops.py), but the next window resize overwrites that size.

## Approach

Introduce a **size mode** on the canvas host (UI-only; not an edit op):

| Mode | Default | Behavior |
|------|---------|----------|
| Fit to window | yes | Canvas expands with the scroll viewport; matplotlib resize keeps updating figsize (current behavior) |
| Locked | no | Canvas fixed to `figsize × dpi` (logical px via `canvas.get_width_height()`); scrollbars if larger than the viewport; window resize does not change figsize |

**Auto-lock:** committing a figure-size edit in the property panel enables Locked so the new size sticks.

```mermaid
flowchart LR
  fitMode[FitToWindow] -->|"window resize"| mplResize[canvas.resizeEvent sets figsize]
  lockToggle[Lock toggle] --> lockedMode[Locked]
  sizeEdit[Figure size field] -->|auto-lock + SetFigureSize| lockedMode
  lockedMode -->|"window resize"| scrollOnly[ScrollArea only]
  lockedMode -->|"figsize change"| fixedPx[setFixedSize from inches x dpi]
```

## Implementation

### 1. [`canvas_host.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\canvas_host.py)

- Wrap the canvas (not the mpl toolbar) in a `QScrollArea`.
- Track `_size_locked: bool = False`.
- Add `sizeLockChanged = Signal(bool)` and methods:
  - `is_size_locked() / set_size_locked(locked: bool)`
  - `_apply_size_mode()` — fit: clear fixed size, `setWidgetResizable(True)`, Expanding policy; locked: `setWidgetResizable(False)`, `setFixedSize(*canvas.get_width_height())` (already device-pixel-ratio aware)
- After `SetFigureSize` / external size changes while locked, call `_sync_locked_canvas_size()` so the widget matches inches×dpi.

### 2. [`property_panel.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\property_panel.py)

- Add a **Lock figure size** checkbox next to the figure-size row (always enabled).
- Emit / call into the host on toggle.
- In `_on_fig_size`: after recording `SetFigureSize`, turn lock **on** and refresh the locked canvas geometry; keep the size field enabled even when no figure artist is selected (already partially true via `_fig_size.setEnabled(is_fig or artist is None)`).
- Optionally show current size whenever lock/fit changes so the field stays accurate after unlock+resize.

### 3. [`main_window.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\src\mpl_figure_editor\gui\main_window.py)

- Add a checkable toolbar/menu action **Lock figure size** (e.g. under View or on the main toolbar) wired to `CanvasHost.set_size_locked`, kept in sync with the property-panel checkbox.
- On undo/redo / session load of `SetFigureSize`, if locked, re-sync canvas fixed size (session listener or after undo/redo paths that already call `draw_idle`).

### 4. Docs

- Short note in [`README.md`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\mpl_figure_editor\README.md) Features: default fit-to-window; lock + figure-size field for fixed publication sizes. No notebook edits unless you ask.

## Out of scope

- Persisting lock mode in `.mfe.json` (view preference only; recorded size ops already replay via `SetFigureSize`).
- Changing default `edit()` API; no new required kwargs.
