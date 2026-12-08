---
name: Paginated subseq debug mode
overview: Add an off-by-default heuristic subsequence debug mode on the paginated decoded-epochs overlays that uses a distinct per-subsequence colormap and draws the same inclusion-gated `(len, tcov)` labels used by the PBE concat export.
todos:
  - id: provider-params
    content: Add enable_heuristic_subsequence_debug_mode + threshold params to DecodedSequenceAndHeuristicsPlotDataProvider.provided_params
    status: completed
  - id: debug-cmap-labels
    content: "In render callback: tab10 cmap when debug; draw inclusion-gated (len, tcov) annotations from subsequences_df; store/clear artists with curves"
    status: completed
  - id: cleanup-path
    content: Update disable/refresh artist cleanup to handle {'curves', 'debug_labels'} storage shape
    status: completed
isProject: false
---

# Paginated heuristic subsequence debug mode

## Gap

[`DecodedSequenceAndHeuristicsPlotDataProvider`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\DisplayFunctions\DecoderPredictionError.py) already draws **merged** split subsequences when `enable_decoded_sequence_and_heuristics_curve=True`, but colors them with a green family cmap (`build_heuristic_subsequence_cmap`) and does **not** draw the `(len_excluding_intrusions, track_coverage_score)` gutter labels from [`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py).

`add_data_overlays` already builds the `partition_result` (including `subsequences_df` with `start_t`/`end_t`/`len_excluding_intrusions`/`track_coverage_score`). No new partition pipeline is needed.

## Approach

Add one controller param, default **False**:

- `enable_heuristic_subsequence_debug_mode: bool = False`

When True (and the normal sequence overlay is enabled):

1. **Distinct colors** — pass `subsequence_cmap='tab10'` into `plot_time_bins_multiple` instead of the green `ListedColormap`.
2. **Same debug labels** — for each merged subsequence in `partition_result.subsequences_df` that passes the same inclusion gates as the export defaults (`len >= 3`, `len_excluding_intrusions >= 5`, `track_coverage_score >= 0.15`), annotate `(len, tcov)` at the subsequence time midpoint, `xy=(mid_t, 1.02)` in `('data', 'axes fraction')`, fontsize `5.25`, color `#013220`, white path stroke — matching `_subfn_format_subseq_heuristic_label` / `_subfn_draw_subsequence_heuristic_labels`.

Threshold overrides live on params (same numeric defaults as the export signature):

- `subseq_debug_label_min_num_time_bins=3`
- `subseq_debug_label_len_ignoring_intrusions=5`
- `subseq_debug_label_track_coverage_score=0.15`

```mermaid
flowchart LR
  addOverlays["add_data_overlays"] --> buildData["build partition_result per epoch"]
  buildData --> pageRender["page render callback"]
  pageRender --> curves["plot_time_bins_multiple"]
  pageRender --> labels["debug labels from subsequences_df"]
  curves -->|"debug mode"| tab10["tab10 colors"]
  curves -->|"normal"| greens["green theme cmap"]
  labels -->|"debug mode only"| gated["inclusion-gated len,tcov"]
```

## Files to change

Primary: [`DecoderPredictionError.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\DisplayFunctions\DecoderPredictionError.py) — `DecodedSequenceAndHeuristicsPlotDataProvider` only.

- Extend `provided_params` with the new flag + three threshold keys.
- In `_callback_update_curr_single_epoch_slice_plot`:
  - Branch cmap on the debug flag.
  - After drawing curves, if debug mode: clear prior label artists for that epoch, filter `subsequences_df`, draw annotations, store artists for cleanup.
  - Store plots as a small dict `{'curves': out, 'debug_labels': [...]}` so page refresh / disable-path removal clears both (update the existing disable/cleanup branch that currently assumes a bare `MatplotlibRenderPlots` or `{'line': ...}`).

No changes to [`stacked_epoch_slices.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Pho2D\stacked_epoch_slices.py) — `add_data_overlays` already registers this provider when `track_length_cm` is set.

No notebook edit in this pass; enable from the Review cell after `add_data_overlays`:

```python
paginated_multi_decoder_decoded_epochs_window.update_params(
    enable_decoded_sequence_and_heuristics_curve=True,
    enable_heuristic_subsequence_debug_mode=True,
)
paginated_multi_decoder_decoded_epochs_window.refresh_current_page()
```

## Non-goals

- Do not revive the commented `show_pre_merged_debug_sequences` pre-merge overlay path.
- Do not change batch-export label code; only mirror its format/thresholds on the paginated path.
- Do not rewrite `plot_time_bins_multiple`.
