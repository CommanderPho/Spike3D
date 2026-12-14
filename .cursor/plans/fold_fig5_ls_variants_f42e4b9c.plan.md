---
name: Fold Fig5 LS variants
overview: Build the three Long/Short Figure 5 variants inside `load_fig5_time_bin_occupancy_contrib_decoded_seconds`, unpack them in the archive notebook load cell, and move their mosaic exports into the existing primary export cell so the standalone variant cell can go away.
todos:
  - id: loader-return-variants
    content: Call build_long_short_variant_decoded_seconds at end of load_fig5... and return fig5_ls_variants as 8th value
    status: completed
  - id: notebook-load-unpack
    content: Update cell 515 unpack + OUTPUTS for _fig5_ls_variants
    status: completed
  - id: notebook-export-fold
    content: Append 3-variant export loop to cell 517; clear standalone cell 518
    status: completed
isProject: false
---

# Fold Fig5 Long/Short variants into load + primary export

## Approach
Wire variant **build** into [`Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) (only call site is archive notebook cell 515). Keep variant **export** in notebook cell 517 (needs `session_track_bounds_df` / `global_bounds_max` from cell 516). Remove standalone cell 518.

`build_long_short_variant_decoded_seconds` already registers the reject predicate internally — no separate notebook `register_rejected_*` call.

```mermaid
flowchart LR
  loadCell[Cell515_load]
  boundsCell[Cell516_bounds]
  exportCell[Cell517_export]
  loadFn["load_fig5... (+ build LS variants)"]
  primary[export primary mosaic]
  variants[export 3 LS variants]
  loadCell --> loadFn --> boundsCell --> exportCell
  exportCell --> primary
  exportCell --> variants
```

## 1. Python — extend the loader
File: [`PhoDiba2023Paper.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) around L10150–10157.

After building `decoded_seconds_by_session_dict` / `fig5_contrib_filtered_dfs`, call:

```python
fig5_ls_variants = cls.build_long_short_variant_decoded_seconds(
    fig5_contrib_df=fig5_contrib_df,
    fig5_contrib_filtered_dfs=fig5_contrib_filtered_dfs,
    all_sessions_ripple_time_bin_df=all_sessions_ripple_time_bin_df,
    additional_filter_predicates=additional_filter_predicates,
    time_bin_size=time_bin_size,
    use_joint_P_x_d_given_t_occupancy=use_joint_P_x_d_given_t_occupancy,
    min_confidence=0.9,
)
```

Return an 8-tuple ending with `fig5_ls_variants` (keep existing 7 values unchanged in order).

## 2. Notebook — cell 515 (load)
File: [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb)

Unpack the new return:

```python
(..., _fig5_contrib_filtered_dfs, _fig5_ls_variants) = Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds(...)
```

Update the OUTPUTS comment to include `_fig5_ls_variants`.

## 3. Notebook — cell 517 (export)
After the existing primary `export_decoded_occupancy_mosaics(...)` block, append the current cell-518 export loop:

- Specs: `('conf90-soft', True, '_LongShort_conf90')`, `('map-longshort', False, '_LongShort_MAP')`, `('subsequence-rejected', True, '_LongShort_subseqReject')`
- Same mosaic kwargs as today (`export_by_animal=True`, heuristic row when present, `export_name_suffix=...`)
- Already-merged Long/Short leaves are safe under default `merge_across_direction=True` (passthrough when `long`/`short` already present)

## 4. Notebook — cell 518
Clear the standalone variant cell (or replace with a one-line note that build/export now live in 515/517) so re-running it does not double-export.

## Out of scope
- Changing primary 4-decoder mosaic behavior
- Re-running exports unless you ask after the edit