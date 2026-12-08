---
name: Subseq heuristic labels
overview: "Gate tiny per-decoder subsequence heuristic debug labels behind `subseq_heuristic_enable_debug_labels=False`, formatting them like OverlayLabelsPlotData (`name: value`, precision=3, multiline) and placing them in the white gutter above each of the 4 1D posteriors."
todos:
  - id: label-lookup
    content: Add subseq_heuristic_enable_debug_labels=False + build label lookup from ripple_subsequences_df (keep when pink strips disabled)
    status: completed
  - id: draw-labels
    content: Add annotate helper using OverlayLabels-style formatting; call above each of the 4 ax_post rows when flag True
    status: completed
isProject: false
---

# Debug subsequence heuristic labels above posteriors

## Context
In dual-cmap / `use_PBE_epochs_from_subsequences` mode, pink strips are cleared and `heuristic_subseq_lookup` is wiped ([`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) ~7035–7038). Labels must be driven by a separate lookup built from `ripple_subsequences_df` and drawn on each `ax_post` into the white spacer above the axes (not a new GridSpec row).

## Defaults (locked in)
- Flag: `subseq_heuristic_enable_debug_labels: bool = False` — labels render **only** when True.
- Scope: **all** per-decoder subsequences from `ripple_subsequences_df` (not only filter-passing), so failing scores are visible.
- Formatting: follow [`OverlayLabelsPlotData`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\DisplayFunctions\DecoderPredictionError.py) (~2014–2083) used by `add_data_overlays(included_columns=['radon', 'wcorr', 'mseq_tcov', 'forwardicity'])`:
  - `np.printoptions(precision=3, suppress=True)`
  - each field as `f"{short_name}: {formatted_value}"`
  - join with `"\n"`
  - short names match overlay dict (`mseq_tcov`, `mseq_len_-intru`, `mseq_dtrav`, `fwdicty` when present)
- Subsequence-level columns (epoch-level `radon`/`wcorr` are N/A here): map available `ripple_subsequences_df` fields → overlay short names:
  - `track_coverage_score` → `mseq_tcov`
  - `len_excluding_intrusions` → `mseq_len_-intru`
  - `total_distance_traveled` → `mseq_dtrav`
  - `forwardicity` → `fwdicty` (only if column present)
- Placement: centered at mid display-x of each subseq interval, just above the posterior via `ax_post.annotate(..., xy=(mid_x, 1.02), xycoords=('data', 'axes fraction'), ha='center', va='bottom', clip_on=False)`, fontsize ~4.5, dark-green text (`#013220`) + light stroke for readability (same family as overlay heuristic theme).

## Implementation

1. **API** — add `subseq_heuristic_enable_debug_labels: bool = False` to the completion-fn signature + kwargs pop + `callback_outputs`.

2. **Build label lookup independently of pink strips**
   - When `ripple_subsequences_df` exists and flag is True, fill `heuristic_subseq_label_lookup: Dict[(decoder, ei), List[dict]]` via the existing parent-start → event-index matching.
   - Store `start_t`, `end_t`, `subsequence_idx`, `is_main`, plus the metric fields above when present.
   - Do **not** clear this lookup when `use_PBE_epochs_from_subsequences` disables pink strips.

3. **Format helper** — nested `_subfn_format_subseq_heuristic_label(row_dict) -> str` mirroring OverlayLabelsPlotData smart float/int formatting and multiline join.

4. **Draw helper** — `_subfn_draw_subsequence_heuristic_labels(ax_post, decoder_name_str, event_i0, event_i1)`:
   - Same wall-clock → display-x mapping as `_subfn_draw_heuristic_subsequence_strip`.
   - Annotate formatted text; skip non-finite / zero-width intervals.

5. **Call site** — after each `ax_post` event loop, if `subseq_heuristic_enable_debug_labels` and lookup non-empty, call the helper for that decoder.

6. **Recipe** — leave default False in production recipe; set `subseq_heuristic_enable_debug_labels=True` in [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy) `completion_fn_override_kwargs` only when actively debugging.
