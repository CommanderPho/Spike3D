---
name: PBE 4decoder concat export
overview: Add a self-contained headless batch completion function that exports one full-session figure of all PBEs decoded by the 4 independent 1D decoders (each paired with a CoM-sorted spike raster) plus pseudo2D (raw non-marginalized + 4-context marginals), with fixed pixels-per-time-bin horizontal concatenation and green borders on shuffle-significant events.
todos:
  - id: impl-pbe-concat-fn
    content: Implement figures_export_pbe_4decoder_pseudo2D_concat_completion_function with nested _subfn_* helpers (including CoM-sorted rasters) in batch_user_completion_helpers.py and register in MAIN_get_template_string
    status: completed
  - id: wire-process-batch-recipe
    content: Wire --only recipe, import, and default kwargs in ProcessBatchOutputs_qclus1246789_Only.ipy
    status: completed
  - id: verify-compile-smoke
    content: Compile/lint check; verify getsource self-containment and chunked PNG export path naming
    status: completed
isProject: false
---

# Full-Session Concatenated PBE 4-Decoder + Rasters + Pseudo2D Export

## Defaults (locked)
- **Delivery**: new batch completion fn in [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py), patterned on [`figures_export_continuous_4decoder_rasters_and_context_completion_function`](pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) (~L4669), plus `--only` wiring in [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy).
- **Significance border**: event is significant if any decoder `|wcorr_z_*| >= 1.96` from `SequenceBased` / `DecodedEpochScoreShuffle` (paper `sig_any_shuffle_z` / `best_overall_wcorr_z`). Prefer per-decoder cols `wcorr_z_{long_LR,long_RL,short_LR,short_RL}` when present, else legacy `wcorr_z_long`/`wcorr_z_short`/`best_overall_wcorr_z`. If shuffle results are missing, export without green boxes and warn.
- **Green boxes are new**: existing limegreen rectangles are lap GT or interactive user-selection patches (`stacked_epoch_slices.perform_update_ax_selected_state`) — do **not** reuse those. Draw fresh full-column `limegreen` `Rectangle`s for shuffle-significant PBEs only.
- **Spike rasters included**: each of the 4 1D decoder posteriors is paired with a CoM-sorted spike raster (same styling as the continuous export: `LineCollection` ticks, shared neuron colors, dark raster background). No measured-position overlay on PBEs.
- **Time bin**: `active_ripple_decoding_time_bin_size` default `0.025` (reuse existing ripple decode when matching).

## Target figure layout

```mermaid
flowchart LR
  subgraph perEvent [Per PBE column width equals n_bins times px_per_bin]
    R0["long_LR posterior"]
    R0r["long_LR CoM-sorted raster"]
    R1["long_RL posterior"]
    R1r["long_RL CoM-sorted raster"]
    R2["short_LR posterior"]
    R2r["short_LR CoM-sorted raster"]
    R3["short_RL posterior"]
    R3r["short_RL CoM-sorted raster"]
    R4["pseudo2D raw non-marginalized n_pos x 4 contexts stacked"]
    R5["4-context marginal likelihood 4 x T"]
  end
  E0[PBE0] --> Gap[gap_px]
  Gap --> E1[PBE1]
  E1 --> Gap2[gap_px]
  Gap2 --> EN[PBEn]
```

Vertical stack (shared display-x across all events; mirrors continuous export decoder pairs):
1. **Rows 0–7**: for each of `long_LR`, `long_RL`, `short_LR`, `short_RL` — posterior (`height_ratio≈2.2`) directly above CoM-sorted spike raster (`height_ratio≈1.5`), with tight `hspace` within a decoder pair and a slightly larger spacer between decoders (same GridSpec pattern as `_subfn_render_time_chunk_figure`).
2. **Row 8**: pseudo2D **raw** `p_x_given_n` with shape `(n_x, 4, n_t)` stacked along y into `(4*n_x, n_t)` (context separators + publication labels via `PlottingHelpers.helper_matplotlib_add_pseudo2D_marginal_labels`). This is the true raw array, **not** `build_non_marginalized_raw_posteriors` (that helper already collapses space → context probs).
3. **Row 9**: per-bin **4-context marginal likelihoods** `(4, n_t)` from `DirectionalPseudo2DDecodersResult.build_non_marginalized_raw_posteriors` / equivalent context-sum marginal (`['long_LR','long_RL','short_LR','short_RL']`).

Horizontal layout:
- Display x is **bin-index space**, not wall-clock time: each time bin → fixed `px_per_bin` (default `10` @ `dpi=150` ⇒ ~`px_per_bin/dpi` inches per bin).
- Longer PBEs (more bins) are wider; all bins across events share the same width.
- Events concatenated left→right with fixed `event_gap_px` (default `3`).
- Significant events: full-height `limegreen` `Rectangle` border around that event’s column (**all 10 rows**), matching GT-box styling from the continuous export.
- **Raster time mapping**: spikes falling inside each PBE’s `[start, stop]` are mapped from wall-clock `t` into that event’s display-x interval via linear interpolation over the event’s time-bin edges (so raster ticks stay aligned with posterior bins under fixed px/bin scaling).

Ultra-wide sessions: split into horizontal chunks when width > `max_chunk_width_px` (default `30000`), stitch with `horizontal_image_stack(..., padding=0)` like the continuous exporter.

## Data / prerequisites

Reuse/ensure:
- `DirectionalLaps`, `DirectionalMergedDecoders`, `TrainTestSplit` (held-out 4 decoders; same cleanup as continuous fn).
- Ripple/PBE epochs via existing `_subfn_build_pbe_epochs_df` pattern (prefer `sess.pbe` / merged ripple `filter_epochs`).
- Decode each of 4 1D decoders on those PBE epochs at `active_ripple_decoding_time_bin_size`; reuse `DirectionalDecodersEpochsEvaluations.decoder_ripple_filter_epochs_decoder_result_dict` when present and tbin matches.
- Decode / reuse `DirectionalMergedDecoders.all_directional_ripple_filter_epochs_decoder_result` for pseudo2D; compute per-epoch raw `p_x_given_n_list` + 4-context marginals.
- Global filtered spikes via `get_proper_global_spikes_df`; prepare per-decoder CoM-sorted spike arrays with the same approach as continuous `_subfn_prepare_decoder_sorted_spikes` (shared neuron color maps, CoM ascending `y`).
- Significance mask: join PBE epochs to `SequenceBased.ripple_score_shuffle` / exported shuffle DF primarily on `start` (atol ~10 ms; paper join also uses `session_name`/`custom_replay_name` when present); `is_sig` if any available `|wcorr_z_*|` or `|best_overall_wcorr_z|` `>= 1.96`.

## Implementation sketch

**New function** (immediately after the continuous export fn):
`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`

Self-contained for `inspect.getsource` (local imports; nested `_subfn_*` only):

- `_subfn_resolve_pbe_epochs_and_significance` — epochs DF + boolean `is_shuffle_significant`
- `_subfn_decode_or_reuse_1d_and_pseudo2d` — 4×1D + pseudo2D `DecodedFilterEpochsResult`s at matching tbin
- `_subfn_prepare_decoder_sorted_spikes` — reuse continuous-export CoM-sort + shared RGBA spike prep
- `_subfn_map_spikes_to_display_x` — clip spikes to each event’s `[start, stop]` and map `t → display_x` using that event’s time-bin edges / display-x span
- `_subfn_build_display_bin_axis` — cumulative display-x edges per event (`n_bins`, `gap_bins = event_gap_px / px_per_bin`)
- `_subfn_stack_pseudo2d_raw` — `(n_x, 4, T) → (4*n_x, T)` with context boundary y-lines
- `_subfn_render_event_chunk_figure` — 10-row GridSpec Agg figure for a contiguous event index range; draw posterior + raster pairs, pseudo2D raw, 4-context marginal into display-x; green borders on significant events
- Chunk by cumulative display width; save PNG under `collected_outputs_path / 'pbe_4decoder_pseudo2D_concat' / f'{BATCH_DATE}-{session}_tbin_{ms}ms_pbe_4decoder_pseudo2D_concat.png'`

Key knobs: `px_per_bin=10`, `event_gap_px=3`, `figsize_height≈18` (taller for raster pairs), `dpi=150`, `max_chunk_width_px=30000`, `shuffle_z_threshold=1.96`, `posterior_cmap='viridis'`, `marginal_cmap='Oranges'` (same vivid-Oranges trim as continuous context track), `raster_bg_color='#111318'`.

## Wiring

- Register in `MAIN_get_template_string` next to the continuous fn.
- In `ProcessBatchOutputs_qclus1246789_Only.ipy`: import, `--only` recipe `figures_export_pbe_4decoder_pseudo2D_concat` (prereqs: `split_to_directional_laps`, `merged_directional_placefields`, `directional_train_test_split`; soft-use `SequenceBased` if present), default kwargs with `active_ripple_decoding_time_bin_size=laps_decoding_time_bin_size`.

## Verification
- `py_compile` + lints on the helper.
- Confirm `inspect.getsource` of the new fn has no unbound module-level refs.
- Smoke: one session PNG with ≥1 significant green box, proportional event widths, 4 posterior+raster pairs, and bottom pseudo2D raw + 4-context marginal rows.
