---
name: spatial dual cmap export
overview: Add a full-timeline 4-decoder PBE concat export that keeps every parent-PBE time bin and paints spatial-subsequence member bins with Blues and non-member bins with Reds, alongside the existing cut-out spatial figure.
todos:
  - id: mask-helpers
    content: Add _member_bin_mask + _imshow_dual_cmap on SpatialSubsequenceExtraction
    status: completed
  - id: full-timeline-export
    content: Implement save_full_timeline_dual_cmap_png (all parent PBEs, Blues/Reds, chunked)
    status: completed
  - id: batch-wire-dual
    content: Call dual-cmap export next to cut-out spatial figure; set callback_outputs path
    status: completed
  - id: dual-cmap-test
    content: Unit test mask span + full-timeline PNG width vs cut-out
    status: in_progress
isProject: false
---

# Full-timeline spatial dual-colormap PBE concat

## Goal

Keep exporting the cut-out `_spatial_subsequences.png`. Add a second figure shaped like `*_pbe_4decoder_pseudo2D_concat.png`: **all parent PBE columns**, no bin deletion, dual colormaps on each 1D posterior row:

- **member bins** (inside any joint spatial subsequence): `Blues`
- **remainder bins**: `Reds`

No gray.

## Approach

```mermaid
flowchart LR
  posts["parent-PBE 1D posteriors"]
  spatialDf["spatial_subsequences_df"]
  mask["per-epoch bool mask from joint windows"]
  dual["column-wise RGBA Blues vs Reds"]
  png["_spatial_subsequences_dual_cmap.png"]
  posts --> dual
  spatialDf --> mask --> dual --> png
```

Reuse the existing dual-cmap composite idea from [`_subfn_imshow_mat_with_dual_cmaps`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) (~6272), but implement it on `SpatialSubsequenceExtraction` so the Agg export path does not depend on the nested completion helper.

## Library: `SpatialSubsequenceExtraction`

In [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py):

1. **`_member_bin_mask(epoch_df, n_t) -> bool[n_t]`**  
   Union of `_joint_windows` `[start_bin, end_bin]` (inclusive). Empty/`n_t==0` → all False.

2. **`_imshow_dual_cmap(ax, mat, member_mask, cmap_member='Blues', cmap_remainder='Reds', vmin=0, vmax=None)`**  
   Normalize once; `rgba = where(member, Blues(normed), Reds(normed))`; `imshow` RGBA. NaN columns stay transparent/black via existing bad handling if needed.

3. **`save_full_timeline_dual_cmap_png(...)`**  
   - Iterate **all** parent epochs in `decoder_results` (not only epochs present in `spatial_df`), so PBEs with no spatial subsequence still appear (all Reds).  
   - Per epoch: full posterior matrices (no cut-out), member mask from that epoch’s `spatial_df` rows.  
   - Horizontal concat across epochs with the same `gap_bins` NaN separators used by `save_outcome_concat_png`.  
   - Chunk by `max_chunk_width_px` / `px_per_bin` like the cut-out exporter.  
   - Title: `Spatial subsequences dual-cmap (Blues=member, Reds=remainder)`; x-label: `time bins (all parent PBE bins kept)`.  
   - Basename suffix used by caller: `_spatial_subsequences_dual_cmap.png`.

Defaults: `cmap_member='Blues'`, `cmap_remainder='Reds'` (overrideable kwargs).

## Batch wiring

In [`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) spatial figure block (~7494):

- After the cut-out `save_outcome_concat_png` call, also call `save_full_timeline_dual_cmap_png` with the same `spatial_decoder_results_ref` / `decoder_names` / `px_per_bin` / gap / dpi.  
- Store path in `callback_outputs['spatial_subsequences_dual_cmap_path']`.  
- Soft-fail in the existing spatial try/except.

No change required to the heuristic `masked_pbe_cmap='gray'` path; this is a separate spatial export. Recipe already has `export_spatial_subsequences=True`.

## Tests

Extend [`tests/test_extract_spatial_subsequences.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\tests\test_extract_spatial_subsequences.py) (or a tiny sibling):

- Fake 2-epoch posteriors + spatial_df covering only the middle of epoch 0.  
- Assert `_member_bin_mask` True only on that span.  
- Call `save_full_timeline_dual_cmap_png` to a temp path; assert file exists and width corresponds to **full** bins + gaps (not cut-out length).

## Out of scope

- Changing the cut-out `_spatial_subsequences.png` behavior  
- Changing heuristic pink-strip / gray dual-cmap on the main PBE concat  
- Finishing the separate step-3 steps-PNG layout tweak (orthogonal)