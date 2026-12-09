---
name: spatial subsequence extraction
overview: Add `extract_spatial_subsequences` to turn each 4-decoder PBE into the minimal set of unidirectional, position-like joint subsequences, export them as their own CSV, and draw both a cut-out outcome figure and a step-by-step explainer from the existing PBE concat batch function.
todos:
  - id: vectorized-pli
    content: Add PositionLikePosteriorScoring.calculate_pli_1d_scores_stack matching the scalar 1D PLI math
    status: completed
  - id: extract-fn
    content: "Add SpatialSubsequenceExtraction.extract_spatial_subsequences: PLI gate, stationary NaNs, existing partitioner, minimal joint cuts, dataframe"
    status: completed
  - id: batch-wire
    content: Call it from figures_export_pbe_4decoder_pseudo2D_concat, export (spatial_subsequences_df) CSV, outcome concat PNG, and one step-by-step PNG
    status: completed
  - id: tests
    content: Synthetic tests for PLI parity, trim, reversal, concurrency, intrusion, stationary drop, and long-gap clock preservation
    status: completed
isProject: false
---

# Extract spatial subsequences from 4-decoder PBEs

## What this is (and is not)

Yesterday’s path in [`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) (about 6965–7108) still runs. It partitions **each decoder’s MAP** with [`SubsequencesPartitioningResult`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py) and judges an event by its **longest** piece.

The new function answers a different question: which **time spans** are each a coherent trajectory, allowing several decoders at once, and which prefix/suffix bins are not part of any trajectory. It does not replace `(ripple_heuristic_subsequences_df)` or the pink strips.

## Algorithm

New class `SpatialSubsequenceExtraction` in [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py), entry point `extract_spatial_subsequences`. One parent PBE at a time, on the posteriors the concat figure already decoded (`decoder_1d_results`).

```mermaid
flowchart TD
  post["4 times p_x_given_n n_pos by n_t"]
  pli["Vectorized 1D PLI plus MAP"]
  gate["Non-position-like and long stationary runs to NaN"]
  part["Existing partitioner per decoder"]
  keep["Keep moving subsequences only"]
  joint["Minimal joint cuts across decoders"]
  out["spatial_subsequences_df"]
  post --> pli --> gate --> part --> keep --> joint --> out
```

1. **Position-like gate.** Score every time bin with a new vectorized `PositionLikePosteriorScoring.calculate_pli_1d_scores_stack` (same math as [`calculate_pli_1d_score`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) at ~7769: peak-relative noise floor, `log(n_pos)` sharpness, track-length RMS locality). Default cutoff `position_like_score_cutoff_1d` (0.55). Bins below the cutoff are NaN on the MAP trace so they cannot start a trajectory. A short run of them can still sit inside a sequence as an intrusion.

2. **Stationary runs are not trajectories.** On the remaining MAP (cm), a run whose positions stay within `same_thresh_cm` (same 5% of long-track length the figure already uses, ~10.7 cm) for more than `max_stationary_bins` (default 4) is set to NaN. Short plateaus inside a sweep stay; zero-diff already does not split in `partition_subsequences_ignoring_repeated_similar_positions`.

3. **Per-decoder coherent runs.** Feed the NaN-gated MAP into `SubsequencesPartitioningResult.init_from_positions_list` with the figure’s existing knobs: `max_ignore_bins=2`, `max_jump_distance_cm=60`. That already splits on direction reversals larger than `same_thresh`, bridges up to 2 intrusion bins, and splits teleports. Drop pieces with `len_excluding_both < min_moving_bins` (default 3) or travel distance `<= same_thresh_cm`.

4. **Minimal joint cuts.** Each kept per-decoder run is `[start_bin, end_bin)` plus a direction. Greedily merge runs into one joint subsequence when they overlap or the gap is `<= max_bridge_bins` (default 2) **and** no decoder would then contain two different directions. A reversal, a jump (already a separate run), or a longer gap starts a new joint subsequence. Overlap across decoders stays one subsequence (the middle panel). Alternating decoders with a short gap stay one subsequence (flicker). Cuts are only those boundaries, so the cut count is minimal for the unidirectional constraint.

5. **Prefix and suffix vs middle.** Leading and trailing bins that belong to no kept run are not members; the outcome figure omits them. **Middle gaps longer than `max_bridge_bins` are also omitted from the x-axis, but `start_t` / `end_t` stay in real session time** so duration and alignment are not rewritten. Intrusion bins inside a kept run stay in that run. A thin gap marker separates joint subsequences in the image (same idea as `event_gap_px`).

## Output CSV

One new file, not a replacement: `(spatial_subsequences_df)_tbin-<dt>.csv` via `build_complete_session_identifier_filename_string`, written whenever the PBE concat completion function runs.

One row per `(parent PBE, joint_subsequence_idx, decoder_name)` for decoders that actually contribute to that joint piece:

- parent identity: `epoch_idx`, `parent_epoch_start`, `parent_epoch_stop`
- `joint_subsequence_idx`, `decoder_name`, `direction` (`+1` / `-1`)
- `start_t`, `end_t`, `start_bin`, `end_bin`
- `n_member_bins`, `n_intrusion_bins`, `total_distance_traveled`, `track_coverage_score`
- `n_decoders_in_joint` (concurrency flag when `> 1`)

## Figures (same completion function)

Hook in [`figures_export_pbe_4decoder_pseudo2D_concat_completion_function`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) immediately after the existing heuristic block (~6971), using the same `decoder_1d_results`, `xbin`, and time edges. Default on for this recipe; no change to pink-strip / `use_PBE_epochs_from_subsequences` behavior. [`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy) already calls that function (`--only figures_export_pbe_4decoder_pseudo2D_concat`), so the new CSV and images run with that recipe.

- **Outcome image.** Second concat, same px/bin layout as the current PBE figure, but each column is one joint subsequence and non-member bins are removed. Inactive decoders in that time window stay visible so simultaneous sweeps line up. Basename suffix `_spatial_subsequences`.
- **Step-by-step explainer.** One example parent PBE (first event with at least 2 joint subsequences and one concurrent pair; overridable by `spatial_subseq_example_epoch_idx`). Rows: raw 4 posteriors, PLI score vs cutoff, MAP with stationary/intrusion/direction, joint cut lines, then the cut-out result. Agg PNG next to the concat export. Matplotlib only, no notebook edits.

## Tests

New [`tests/test_extract_spatial_subsequences.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\tests\test_extract_spatial_subsequences.py), synthetic Gaussians on a fake track (no session data):

- vectorized PLI matches `calculate_pli_1d_score` on uniform, delta, and a narrow Gaussian
- diffuse epoch yields no rows
- one ramp with junk prefix/suffix yields one subsequence whose `start_t`/`end_t` exclude that junk
- reversal becomes two joint subsequences
- two decoders overlapping in time become one joint subsequence with `n_decoders_in_joint == 2`
- a one-bin hole inside a ramp stays one run (`n_intrusion_bins >= 1`)
- a long flat run is dropped
- a gap longer than `max_bridge_bins` splits, and the two `start_t` values stay on the original clock

## Efficiency

PLI is one pass over `(n_pos, n_t)` per decoder per PBE (entropy and RMS along position, no Python loop over time). Partition and the joint merge run on the handful of kept intervals, not on all session time. The explainer figure is one event, not every PBE.
