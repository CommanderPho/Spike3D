---
name: Masked non-subseq PBEs
overview: Add `keep_non_subsequence_PBEs_masked` so when subsequence-as-PBE mode is on, original parent PBEs stay in the concat at low opacity while passing subsequence events render at full opacity for emphasis.
todos:
  - id: kwargs-doc
    content: Add keep_non_subsequence_PBEs_masked + masked_pbe_opacity kwargs, parsing, callback_outputs, docstring
    status: completed
  - id: combine-events
    content: "When masked mode: concat parent PBEs + subsequence epochs, sort, set per_event_draw_alpha, re-decode display set"
    status: completed
  - id: render-alpha
    content: Apply per-event alpha to imshows, rasters, and shuffle borders in _subfn_render_event_chunk_figure
    status: completed
isProject: false
---

# Keep non-subsequence PBEs masked in concat export

## Locked decisions
- New kwarg: `keep_non_subsequence_PBEs_masked: bool = True` (only applies when `use_PBE_epochs_from_subsequences=True`).
- Companion opacity: `masked_pbe_opacity: float = 0.18` (full-opacity subsequences stay `1.0`).
- When masked mode is on: display events = **original parent PBEs** (masked) **+** deduped passing subsequence intervals (normal), sorted by `start` then `is_subsequence_event` (parents before subseqs on ties).
- When `keep_non_subsequence_PBEs_masked=False`: keep today’s replace-only-subsequences behavior.
- CSV export of `PBE_epochs_from_subsequences_df` unchanged.
- Pink strips stay off whenever `use_PBE_epochs_from_subsequences=True`.
- Limegreen shuffle borders use the same per-event alpha (masked events get dim borders).

## Target
[`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) — signature ~5873; subsequence replace block ~6912–6954; render imshows/rasters in `_subfn_render_event_chunk_figure` ~636–800.

```mermaid
flowchart TD
  parentDecode[Decode parent PBEs for heuristics] --> buildSub[Build filtered PBE_epochs_from_subsequences_df]
  buildSub --> csv[Export CSV]
  csv --> mode{keep_non_subsequence_PBEs_masked?}
  mode -->|False| onlySub[Display = subsequences only alpha 1]
  mode -->|True| merge[Display = parents alpha masked + subseqs alpha 1 sorted by start]
  onlySub --> redecode[Re-decode display events]
  merge --> redecode
  redecode --> render[Render with per-event imshow/raster alpha]
```

## Implementation

### 1. Kwargs + outputs
Add to signature / kwargs parsing / print / `callback_outputs`:
- `keep_non_subsequence_PBEs_masked`
- `masked_pbe_opacity`
- `n_masked_parent_pbe_events` (when applicable)

Update docstring: document masked-vs-replace behavior under `use_PBE_epochs_from_subsequences`.

### 2. Build combined display epochs (~6912–6954)
Before mutating `pbe_epochs_df`, snapshot `parent_pbe_epochs_df = pbe_epochs_df[['start','stop','mid','duration']].copy()`.

After CSV + non-empty subsequence check:
- Build `display_subseq_epochs_df` as today (dedupe `start`/`stop`).
- If **not** masked mode: current path (replace `pbe_epochs_df` with subsequences only; all alphas `1.0`).
- If masked mode:
  - `parent_part`: copy of `parent_pbe_epochs_df` with `is_subsequence_event=False`
  - `subseq_part`: display subsequences with `is_subsequence_event=True`
  - `pbe_epochs_df = concat([parent_part, subseq_part]).sort_values(['start','is_subsequence_event']).reset_index(drop=True)`
  - `per_event_draw_alpha = where(is_subsequence_event, 1.0, masked_pbe_opacity)`
- Always set `pbe_filter_epochs` from the final `pbe_epochs_df` and **re-decode** 1D (and later existing pseudo2D decode) on that combined set.
- Store `per_event_draw_alpha` as a module-level list/array closed over by `_subfn_render_event_chunk_figure` (default all `1.0` when mode off).

### 3. Apply per-event alpha in `_subfn_render_event_chunk_figure`
For each event `ei` in the chunk loops, `ev_alpha = float(per_event_draw_alpha[ei])`:
- All `imshow(...)` calls (1D posteriors, pseudo2D raw, context marginals, cum context, cum occupancy): pass `alpha=ev_alpha`.
- Raster `LineCollection`: scale `disp_spk_rgba[:, 3] *= ev_alpha` before drawing.
- Shuffle-significance `Rectangle` borders: `edgecolor` with alpha, or `set_alpha(ev_alpha)` on the patch.

### 4. Small polish
- Print counts: masked parents vs subsequence events.
- Filename suffix unchanged unless already customized by caller.

## Files
- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) only
