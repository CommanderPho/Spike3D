---
name: Subseq PBE epochs
overview: When a new opt-in kwarg is enabled, promote heuristic subsequences into inclusion-filtered epoch candidates (`PBE_epochs_from_subsequences_df`), export that CSV, then rebuild the PBE concat figure from those subsequence intervals instead of full parent PBEs.
todos:
  - id: kwarg-helper
    content: Add use_PBE_epochs_from_subsequences + nested _subfn_build_PBE_epochs_from_subsequences_df with len/heuristic/aclu filters
    status: completed
  - id: csv-and-replace
    content: Export CSV; dedupe to display epochs; re-decode 1D+pseudo2D; disable pink strips; update callback_outputs
    status: completed
  - id: docstring-attrs
    content: Update function docstring/uses metadata for the new path
    status: completed
isProject: false
---

# Promote heuristic subsequences to filtered PBE epochs

## Locked decisions
- Figure mode: **replace events with passing subsequences** (not parent-PBE filter).
- New kwarg: `use_PBE_epochs_from_subsequences: bool = False` (opt-in).
- Do **not** recompute heuristic partitions on subsequence windows; reuse `len_excluding_intrusions` / `track_coverage_score` already on `ripple_subsequences_df`.
- Thresholds match existing PBE criteria:
  - min bins: `len >= 2` (same intent as decode paths’ ≥2·dt)
  - heuristic: `len_excluding_intrusions >= 5` and `track_coverage_score >= 0.35` (`HeuristicThresholdFiltering.filter_thresholds_dict`)
  - min unique aclus: `co_filter_epochs_and_spikes` + `track_templates.min_num_unique_aclu_inclusions_requirement(..., required_min_percentage_of_active_cells=0.333333)`
- CSV keeps all passing decoder×subsequence rows (with parent identity). Figure events are **deduped** to unique `(start_t, end_t)` (parent metadata from first surviving row).
- When this mode is on, pink parent-PBE strips are off (each displayed event is already one subsequence); force subsequence compute even if `split_PBEs_on_heuristic_subsequences=False`.

## Target
[`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) (~5866). Existing subsequence block (~6767–6817) already builds `ripple_subsequences_df` from this figure’s 1D parent-PBE decodes.

```mermaid
flowchart TD
  parentDecode[Decode parent PBEs] --> heur[compute_all_heuristic_scores]
  heur --> flat[build_ripple_subsequences_df]
  flat --> cand[Build candidate epochs start_t/end_t + parent cols]
  cand --> filt["Filter: len, heuristic cols, n_unique_aclus"]
  filt --> csv[Export PBE_epochs_from_subsequences_df.csv]
  filt --> dedupe[Dedupe unique start_t/end_t for display]
  dedupe --> redecode[Re-decode 1D + pseudo2D on subsequence epochs]
  redecode --> png[Render concat PNG]
```

## Implementation

### 1. Kwargs + nested helper
Add to the completion-function signature:
- `use_PBE_epochs_from_subsequences: bool = False`
- `required_min_percentage_of_active_cells: float = 0.333333` (for aclu floor)
- `min_num_time_bins_for_subsequence_pbe: int = 2`

Add nested `_subfn_build_PBE_epochs_from_subsequences_df(ripple_subsequences_df, spikes_df, track_templates, curr_active_pipeline, ...)` that:
1. Copies `ripple_subsequences_df`.
2. Sets epoch-like cols: `start=start_t`, `stop=end_t`, `duration=stop-start`, synthetic `label`.
3. Keeps parent cols: `parent_epoch_start/stop/label`, `epoch_idx`, `ripple_idx`, `decoder_name`, `subsequence_idx`, plus metric cols `len`, `len_excluding_intrusions`, `track_coverage_score`, `total_distance_traveled`, `is_main`.
4. Filters:
   - `len >= min_num_time_bins_for_subsequence_pbe`
   - `(len_excluding_intrusions >= 5) & (track_coverage_score >= 0.35)` (read thresholds from `HeuristicThresholdFiltering.filter_thresholds_dict` when importable; else hardcode those defaults)
   - rename/ensure `start`/`stop`/`label`, then `co_filter_epochs_and_spikes(...)` with `included_aclus=track_templates.any_decoder_neuron_IDs` and the dynamic min-aclu requirement
5. Returns filtered `PBE_epochs_from_subsequences_df`.

### 2. Wire into export path after parent decode + heuristic compute
When `use_PBE_epochs_from_subsequences` is True:
1. Ensure heuristic compute runs (same knobs as today’s strip path: `max_ignore_bins=2`, `same_thresh_cm=long_LR*0.05`, `max_jump_distance_cm=60`).
2. Build + filter `PBE_epochs_from_subsequences_df`.
3. Export CSV under `self.collected_outputs_path` with identifier like `(PBE_epochs_from_subsequences_df)_tbin-{dt}` (same naming style as `ripple_heuristic_subsequences_df` ~1000–1004).
4. Build display epochs: drop duplicates on `['start','stop']`, reset `label` to `0..n-1`, set `pbe_epochs_df` / `pbe_filter_epochs` from that frame.
5. **Re-decode** 1D + pseudo2D on these subsequence epochs (reuse existing decode loops ~6760–6765 / ~6820); replace `decoder_1d_results` / `pseudo2d_result` used downstream.
6. Set `enable_heuristic_subseq_strips=False` for this mode (events are already subsequences).
7. Continue existing chunk render / shuffle-sig / PNG save unchanged against the new event list.
8. Record in `callback_outputs`: flag, CSV path, `n_pbe_epochs_from_subsequences`, `n_display_subsequence_events`.

If zero subsequences pass: warn and abort this mode’s figure with a clear error (or skip PNG); still write the (empty) CSV when possible.

### 3. Defaults wiring
In [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy), leave the new kwarg **unset/False** in recipe defaults (opt-in). No notebook edit unless you ask later.

## Files
- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) — kwarg, nested builder, CSV export, re-decode + event replacement

## Out of scope
- Changing `HeuristicThresholdFiltering` defaults
- Continuous 4-decoder export
- Editing `ReviewOfWork_2026-04-01.ipynb` unless requested
