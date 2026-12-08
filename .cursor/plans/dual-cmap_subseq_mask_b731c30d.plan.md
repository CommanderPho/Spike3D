---
name: Dual-cmap subseq mask
overview: "In `figures_export_pbe_4decoder_pseudo2D_concat_completion_function`, replace the current opacity-fade masking (`masked_pbe_opacity`) with dual-colormap column compositing: greyscale for non-subsequence bins, primary cmap (viridis/Oranges/magma) for subsequence bins at full opacity."
todos:
  - id: helpers-dual-cmap
    content: Replace bin-alpha helpers with subseq boolean mask + dual-cmap RGBA imshow
    status: completed
  - id: wire-call-sites
    content: Build grey masked cmap; update heatmap + raster draw paths and docs/logs/callback outputs
    status: completed
isProject: false
---

# Dual-cmap for non-subsequence PBE bins

## Target
[`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) — `figures_export_pbe_4decoder_pseudo2D_concat_completion_function` (~5870–7315).

## Current behavior
When `keep_non_subsequence_PBEs_masked=True` (with `use_PBE_epochs_from_subsequences=True`):
- `_subfn_bin_alphas_for_event` sets per-bin alpha to `1.0` (subseq) or `masked_pbe_opacity` (else)
- `_subfn_imshow_mat_with_bin_alphas` multiplies RGBA alpha by those values
- Raster spikes get the same alpha fade

## New behavior
Keep parent-PBE columns and the same per-bin subsequence membership test, but **stop fading opacity**. Instead:
- **Subsequence bins** → primary panel cmap (`posterior_cmap` / viridis by default; also `context_cmap`, `occupancy_cmap` on those rows)
- **Non-subsequence bins** → greyscale cmap (`gray`), full opacity
- Rasters: desaturate non-subseq spikes to greyscale luminance at full alpha (same membership test; no opacity fade)

```mermaid
flowchart LR
  bins[Per_bin_subseq_mask] --> composite[Column_RGBA_composite]
  mat[Posterior_matrix] --> norm[Normalize_vmin_vmax]
  norm --> active[Primary_cmap_RGBA]
  norm --> grey[Grey_cmap_RGBA]
  active --> composite
  grey --> composite
  composite --> imshow[imshow_RGBA]
```

## Concrete edits (minimal)

1. **API / docs**
   - Keep `keep_non_subsequence_PBEs_masked` flag name (mode still means “keep parents, mark non-subseq”).
   - Add `masked_pbe_cmap: str = 'gray'` (kwargs-poppable).
   - Keep accepting `masked_pbe_opacity` for backward compatibility with [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy) (`masked_pbe_opacity=0.35`) but **stop using it for drawing**; document as unused/legacy in the docstring.
   - Update docstring + log lines that currently say “opacity=…”.

2. **Helpers**
   - Rename/repurpose `_subfn_bin_alphas_for_event` → `_subfn_bin_subseq_mask_for_event(...)` returning `bool` array (`True` = overlaps a passing subsequence interval). Same wall-clock edge overlap logic as today.
   - Replace `_subfn_imshow_mat_with_bin_alphas` with `_subfn_imshow_mat_with_dual_cmaps(ax, mat, extent, cmap_active, cmap_masked, vmin, vmax, bin_is_subseq, zorder=2.0)`:
     - Normalize once
     - `rgba_active = cmap_active(normed)`, `rgba_masked = cmap_masked(normed)`
     - Per column: pick active vs masked from `bin_is_subseq`
     - `imshow` the composited RGBA at full opacity

3. **Cmap construction** (near existing `posterior_cmap = get_heatmap_cmap(...)`)
   - Build one shared greyscale: `masked_heatmap_cmap = get_heatmap_cmap(cmap=masked_pbe_cmap, bad_color='black', under_color='black', over_color='white')`
   - Pass `(posterior_cmap, masked_heatmap_cmap)`, `(context_cmap, masked_heatmap_cmap)`, `(occupancy_cmap, masked_heatmap_cmap)` at the five existing dual-draw call sites (1D posteriors, pseudo2D raw, context marginal, cum context, cum soft occ).

4. **Raster path** (~6506–6517)
   - Replace alpha multiply with greyscale conversion for spikes outside subsequence intervals:
     - `Y = 0.299 R + 0.587 G + 0.114 B`; set RGB to `Y`, keep alpha unchanged.

5. **Callback / prints**
   - Store `masked_pbe_cmap` in `callback_outputs`; leave `masked_pbe_opacity` recorded if still accepted.
   - Update in-place mask print to report dual-cmap instead of opacity.

No recipe change required in the `.ipy` file unless you want to drop the now-inert `masked_pbe_opacity` kwarg later.