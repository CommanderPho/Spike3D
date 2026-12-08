---
name: In-place subseq mask
overview: Fix `effective_keep_masked` so parent PBEs remain the only concat columns and non-subsequence time bins within each parent are drawn at `masked_pbe_opacity`, with subsequence intervals at full opacity (no separate subsequence columns).
todos:
  - id: fix-assembly
    content: Keep parent-only events in effective_keep_masked; build per-parent passing subseq intervals; skip re-decode
    status: completed
  - id: bin-alphas
    content: Compute per_event_bin_alpha from bin edges vs passing subsequence intervals
    status: completed
  - id: render-inplace
    content: Apply per-bin alpha to imshows and spike rasters; update docstring
    status: completed
isProject: false
---

# Fix masked mode: dim non-subsequence bins in place

## Locked decisions
- `effective_keep_masked=True`: display events stay **parent PBEs only** (same count/order as pre-subsequence decode).
- Do **not** append subsequence intervals as extra concat columns.
- Within each parent column, time bins overlapping any **passing** subsequence (`PBE_epochs_from_subsequences_df`) use alpha `1.0`; all other bins use `masked_pbe_opacity`.
- Parents with no passing subsequences: entire event at `masked_pbe_opacity`.
- `effective_keep_masked=False`: unchanged replace-with-subsequences + re-decode path.
- CSV export of `PBE_epochs_from_subsequences_df` unchanged.
- Skip re-decode when masked mode keeps parent epochs (reuse existing parent `decoder_1d_results` / `pbe_filter_epochs`).

## Target
[`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) — combine block ~6978–7013; render loops that currently use whole-event `per_event_draw_alpha` (~6525+).

```mermaid
flowchart TD
  parents[Parent PBE columns] --> bins[Per-bin wall-clock edges]
  passDF[Passing subsequences CSV DF] --> match[Match intervals to parent by start]
  bins --> alpha[per_event_bin_alpha]
  match --> alpha
  alpha --> draw[imshow/raster with per-column alpha]
```

## Implementation

### 1. Fix epoch assembly when `effective_keep_masked`
Replace the parent+subseq `concat` block with:
- Keep `pbe_epochs_df = parent_pbe_epochs_df` (and `n_total_pbes`).
- Build `per_event_passing_subseq_intervals: List[List[Tuple[float,float]]]` by matching each deduped passing subsequence to a parent via `parent_epoch_start` ±0.01 s (same as strip matching), else `epoch_idx` fallback.
- Set `per_event_draw_alpha = ones(n_total_pbes)` (whole-event alpha unused for dimming).
- **Do not** rebuild `pbe_filter_epochs` / re-decode 1D in this branch (already decoded on parents).
- Still disable pink strips in `use_PBE_epochs_from_subsequences` mode (opacity does the emphasis).
- Print: parents kept; n passing subsequence intervals used for in-place mask.

### 2. Build per-bin alphas after posteriors exist
After `per_event_n_bins` / time-bin edges are available for each parent event, compute `per_event_bin_alpha: List[NDArray]`:
- For event `ei` with `n` bins and edges `e[0..n]`, bin `j` alpha = `1.0` if `[e[j], e[j+1]]` overlaps any passing interval for that parent, else `masked_pbe_opacity`.
- If edges unavailable, fall back to centers from decode time windows.

Store as a closure variable for `_subfn_render_event_chunk_figure`.

### 3. Apply per-bin alpha in render (not whole-event alpha)
Add a small nested helper `_subfn_imshow_mat_with_bin_alphas(ax, mat, extent, cmap, vmin, vmax, bin_alphas, zorder=2.0)`:
- Normalize `mat` with vmin/vmax, map through cmap → RGBA `(n_y, n_t, 4)`, multiply `[..., 3]` by `bin_alphas` (broadcast), `imshow` the RGBA.

Use it for 1D posteriors, pseudo2D raw, context marginals, cum context, cum occupancy when `per_event_bin_alpha` is populated; otherwise keep current solid `alpha=ev_alpha` path for replace-only mode.

Rasters: for each spike at wall-clock `t`, set alpha to `1.0` if `t` lies in a passing subsequence interval for that event, else `masked_pbe_opacity` (instead of multiplying all spikes by whole-event alpha).

Shuffle borders: leave at full opacity on the parent column (or keep current per-event alpha=1).

### 4. Docs
Update docstring: masked mode dims non-subsequence **time within parent PBE columns**, not separate subsequence events.

## Files
- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) only
