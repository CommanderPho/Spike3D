---
name: Fig5 subsequence occupancy
overview: Extend Figure 5’s existing PBE-filtered occupancy path so subsequence-included time bins become a load config and mosaic row (`SubsequenceReplays`), parallel to heuristic/spearman filtering.
todos: []
isProject: false
---

# Figure 5 subsequence-only decoded occupancy variant

## Context

Figure 5 already filters PBE time-bin occupancy contrib rows by joining to `all_sessions_ripple_time_bin_df` and applying `additional_filter_predicates` keys via [`Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) (`pbe_filtered_configs`) and `_fig5_contrib_filtered_df_for_predicate`. Export then adds mosaic rows through [`export_decoded_occupancy_mosaics`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) + `add_filtered_pbes_as_replays_row` (`Replays` / `SpearmanReplays`).

The Fig4 work already attaches `is_in_passing_heuristic_subsequence` on ripple time bins and registers the predicate. Fig5 at `time_bin_size=0.075` can reuse that mask: overlap was computed in absolute session time, so 0.075 bins that overlap subsequence intervals remain valid.

```mermaid
flowchart LR
  maskCol["ripple_time_bin_df.is_in_passing_heuristic_subsequence"] --> join[Join to fig5 contrib PBE rows]
  join --> subCfg["decoded_seconds_by_session_dict['subsequence-filtered']"]
  subCfg --> mosaicRow["mosaic row SubsequenceReplays"]
```

## Locked approach

Mirror heuristic/spearman exactly:
- Config key: `subsequence-filtered`
- Predicate: `is_in_passing_heuristic_subsequence`
- Mosaic row key: `SubsequenceReplays`
- Laps + full `PBEs` rows unchanged; subsequence occupancy is an additional filtered PBE row (the “instead of whole PBEs” content for that row)

## Implementation

### 1. `Figure5.export_decoded_occupancy_mosaics` ([`PhoDiba2023Paper.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) ~10151)

Add `enable_subsequence_filtered_row: bool = False`. When True:
- Require `decoded_seconds_by_session_dict['subsequence-filtered']`
- `add_filtered_pbes_as_replays_row(..., replays_key='SubsequenceReplays')`
- Append `'SubsequenceReplays'` to `epoch_row_names_list` and `'subsequence'` to `title_parts`
- Record the flag in the returned `out` dict (same pattern as heuristic/spearman)

### 2. `Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds` (~9712)

When `is_in_passing_heuristic_subsequence` is among requested predicate keys, assert the column exists on `all_sessions_ripple_time_bin_df` (parallel to the existing `is_heuristic_passing` parent-column assert). No other loader logic change — `_fig5_contrib_filtered_df_for_predicate` already handles arbitrary predicates.

### 3. Archive notebook Figure 5 cells (~512 load, ~515 export)

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb):

- Extend `pbe_filtered_configs` with `('subsequence-filtered', 'is_in_passing_heuristic_subsequence')` (keep existing heuristic/spearman entries).
- Set `enable_subsequence_filtered_row=True` in the export call (and pass it through `export_decoded_occupancy_mosaics`).

Prerequisite: Figure 4 setup cell that runs `merge_subsequence_interval_mask_onto_ripple_time_bin_df` and registers the predicate must run before the Fig5 load cell.

## Out of scope

- Recomputing batch `fig5_time_bin_occupancy_contrib` CSVs
- Replacing the default full-PBE mosaic row (variant is the extra `SubsequenceReplays` row)
- Changing subsequence CSV discovery / preferred tbin
