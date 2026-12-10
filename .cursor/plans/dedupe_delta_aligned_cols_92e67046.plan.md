---
name: Dedupe delta_aligned cols
overview: Remove synonym/duplicate delta-relative columns from SpatialSubsequencePosthocExplorer and standardize exclusively on `delta_aligned_*` names.
todos:
  - id: rename-helper
    content: Rename add_delta_rel_time_columns → add_delta_aligned_time_columns; only write delta_aligned_* cols; drop delta_rel_* / dedupe columns
    status: completed
  - id: update-callers
    content: Update enrich_spatial_df, build_epoch_browser_widget, preview_epoch_df, resolve_target_start_t_from_epoch_df to delta_aligned-only naming
    status: completed
isProject: false
---

# Deduplicate and standardize delta-aligned columns

## Problem
[`add_delta_rel_time_columns`](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py) currently writes three synonym parent columns (`delta_aligned_parent_start`, `delta_rel_start_t`, `delta_t_rel_start_t`) with the same values. Combined with notebook merge + browser re-enrichment, the preview table shows redundant columns; `preview_epoch_df` also lists the synonym names first, amplifying the clutter. Literal duplicate names can also survive via `rest = [c for c in epoch_df.columns if c not in front]` when `columns` has repeats.

## Approach
In [`PendingNotebookCode.py`](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py) (`SpatialSubsequencePosthocExplorer` only):

1. **Rename** `add_delta_rel_time_columns` → `add_delta_aligned_time_columns`.
2. **Write only** these derived columns (overwrite in place, never aliases):
   - `delta_aligned_parent_start` ← `parent_epoch_start - t_delta` (keep existing name used by filter widgets + notebook)
   - `delta_aligned_start_t` ← `start_t - t_delta`
   - `delta_aligned_end_t` ← `end_t - t_delta`
3. **Drop synonym leftovers** if present: `delta_rel_start_t`, `delta_t_rel_start_t` (and any other `delta_rel_*`).
4. **Dedupe column Index** at start/end of the helper: `out_df = out_df.loc[:, ~out_df.columns.duplicated(keep='last')]` so repeated names cannot accumulate.
5. **Update callers / docs**:
   - `enrich_spatial_df` docstring + call site
   - `build_epoch_browser_widget` call
   - `preview_epoch_df` preferred order: only `delta_aligned_parent_start`, `delta_aligned_start_t`, `delta_aligned_end_t` (no `delta_rel_*`)
   - `resolve_target_start_t_from_epoch_df` fallback list: drop `delta_rel_start_t`; keep `delta_aligned_parent_start`, `delta_aligned_start_t`

No notebook cell edits required — notebook already uses `delta_aligned_parent_start`; browser will stop re-adding synonyms after re-import.