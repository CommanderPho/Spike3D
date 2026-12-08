---
name: PBE subsequence highlight axes
overview: "Add `split_PBEs_on_heuristic_subsequences: bool=True` to `figures_export_pbe_4decoder_pseudo2D_concat_completion_function`, recompute heuristic subsequences on the figure’s 1D PBE decodes when enabled, and insert a thin pink interval strip under each 1D posterior in the concat GridSpec."
todos:
  - id: kwarg-and-compute
    content: Add split_PBEs_on_heuristic_subsequences kwarg; after decoder_1d_results, compute heuristic scores + build_ripple_subsequences_df and event/decoder lookup
    status: completed
  - id: gridspec-pink-strips
    content: Expand per-decoder GridSpec to insert thin strip under each posterior; draw pink intervals + subsequence_idx labels mapped to display-x
    status: completed
  - id: wire-ipy-defaults
    content: Pass split_PBEs_on_heuristic_subsequences=True in ProcessBatchOutputs recipe and default completion kwargs; update comment near line 107
    status: completed
isProject: false
---

# Highlight heuristic subsequences on PBE 4-decoder concat export

## Target
[`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) (~5866) — the function behind `--only figures_export_pbe_4decoder_pseudo2D_concat` in [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy:107).

**Locked decisions**
- Default `split_PBEs_on_heuristic_subsequences=True`.
- Show **all** subsequences for that decoder (not main-only), labeled with `subsequence_idx`.
- Compute partitions from **this figure’s** `decoder_1d_results` (always re-decoded above ~6675), not stale pipeline `Heuristics` — those may come from different epochs/decoders (held-out TrainTestSplit) and would misalign with the drawn posteriors.

```mermaid
flowchart TD
  decode[decoder_1d_results per PBE] --> heur[compute_all_heuristic_scores]
  heur --> flat[build_ripple_subsequences_df]
  flat --> map[map start_t/end_t to display-x per event]
  map --> strip[thin pink interval axes under each 1D posterior]
```

## Implementation

### 1. Kwarg + resolve subsequences DF
In the completion function signature, add:

`split_PBEs_on_heuristic_subsequences: bool = True`

After `decoder_1d_results` is built (~6675–6680), when the flag is True:

1. Local-import `HeuristicReplayScoring`, `HeuristicsResult` (keep SLURM `getsource` self-containment).
2. Call `HeuristicReplayScoring.compute_all_heuristic_scores(track_templates=track_templates, a_decoded_filter_epochs_decoder_result_dict=decoder_1d_results, ...)` with the same heuristic knobs used elsewhere (`max_ignore_bins=2`, `same_thresh_cm` from long track × 0.05 or existing defaults, `max_jump_distance_cm=60`).
3. `ripple_subsequences_df = HeuristicsResult.build_ripple_subsequences_df(partition_result_dict, decoder_1d_results)`.
4. Build a fast lookup keyed by `(decoder_name, event_idx)` by matching `parent_epoch_start` to `pbe_epochs_df['start']` with atol `0.01` (same as shuffle-sig join). Store rows with `start_t`, `end_t`, `subsequence_idx`, `is_main`.

On failure: warn, set flag effective False, continue export without strips (do not abort the PNG).

Record in `callback_outputs`: `split_PBEs_on_heuristic_subsequences`, `n_heuristic_subsequence_rows`.

### 2. Thin strip axes in `_subfn_render_event_chunk_figure`
Current per-decoder GridSpec block is 3 rows (`post 2.2`, `rast 1.5`, `spacer 0.32`) with `slot_post = dec_i * 3` (~6295–6320).

When enabled, expand to **4 rows per decoder**:

- `post` 2.2
- `subseq_strip` **0.28** (new)
- `rast` 1.5
- spacer 0.32 (last decoder slightly smaller as today)

Recompute absolute slots for `slot_raw` / `slot_marg` / `slot_cum_ctx` / `slot_occ` as `4 * 4 + …` instead of `4 * 3 + …`. Slightly increase `figsize_height` when enabled (e.g. +1.2) so vertical density stays readable.

Nested helper `_subfn_draw_heuristic_subsequence_strip(ax_strip, decoder_name, event_i0, event_i1, ...)`:

- Black face; no y ticks/labels (optional left label `"Subseq"` on first chunk only).
- For each event in the chunk, map each subsequence interval wall-clock → display-x with the same linear frac used by `_subfn_map_spikes_to_display_x` over `[ev_t0, ev_t1] → [dx0, dx1]`.
- Draw filled pink `Rectangle` (`#ff69b4` / hotpink, alpha ~0.85) for each span; put `str(subsequence_idx)` centered in the interval (white text with dark stroke if needed for contrast). Main subsequence can use a slightly brighter edge or thicker outline.
- `set_xlim(chunk_x0, chunk_x1)`; include `ax_strip` in `axes_for_borders` so limegreen shuffle-sig borders still wrap the strip.

### 3. Wire ProcessBatchOutputs defaults
In [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy):

- Recipe `completion_fn_override_kwargs` (~296) and default kwargs dict (~649): add `split_PBEs_on_heuristic_subsequences=True`.
- Comment near line 107: note that heuristic subsequence pink strips are on by default.

No new `--only` recipe; existing command stays valid.

## Files
- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) — kwarg, compute, GridSpec + draw helper
- [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/ProcessBatchOutputs_qclus1246789_Only.ipy) — pass default True in recipe/default kwargs

## Out of scope
- Changing which PBEs are exported / re-decoding on subsequence windows only
- Continuous 4-decoder export (`figures_export_continuous_4decoder_rasters_and_context`)
- Notebook edits beyond the `.ipy` wiring above
