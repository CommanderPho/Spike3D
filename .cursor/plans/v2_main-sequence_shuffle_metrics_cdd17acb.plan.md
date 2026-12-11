---
name: V2 main-sequence shuffle metrics
overview: Pick a V1-style "main run" from each epoch/decoder's V2 subsequences and report ss2_mseq_len, ss2_mseq_tcov, ss2_mseq_dtrav. Those three become the only V2 metrics in the shuffle significance test. Also add the all-run totals ss2_sum_seq_len, ss2_sum_seq_tcov, ss2_sum_seq_dtrav, which are computed and z-scored but not used for significance. The six existing ss2_* metrics are still computed and z-scored.
todos:
  - id: names
    content: Add SHUFFLE_V2_PRIMARY_METRIC_NAMES; SHUFFLE_V2_METRIC_NAMES = primary + ss2_sum_seq_* + six existing
    status: completed
  - id: compute
    content: Main-run ranking + fill ss2_mseq_len/tcov/dtrav and ss2_sum_seq_len/tcov/dtrav in compute_shuffle_v2_score_arrays
    status: completed
  - id: real-guard
    content: Change _ensure_real_score_arrays guard key to ss2_mseq_len
    status: completed
  - id: significance
    content: Use SHUFFLE_V2_PRIMARY_METRIC_NAMES in batch significance test; update docstring/WARN
    status: completed
  - id: paper
    content: Add ss2_mseq_* to PhoDiba2023Paper.SHUFFLE_TRANSFER_METRIC_NAMES
    status: completed
isProject: false
---

# V2 main-sequence shuffle metrics

## Approach

In [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py), `compute_shuffle_v2_score_arrays` (around line 3797) already groups the V2 runs by `(epoch_idx, decoder_name)`. Inside that loop, choose the main run the same way V1 does (lines 1619-1624, which rank by length, then `total_distance_traveled`, then `track_coverage_score`, then index):

- First, the largest `n_member_bins`.
- Ties go to the larger `total_distance_traveled`, then the larger `track_coverage_score`, then the earliest `start_t`.
- The ranking uses `np.lexsort` on negated keys, like V1.

From the main run, write:
- `ss2_mseq_len`: the main run's `n_member_bins`, a count of time bins (the same units as V1's `mseq_len`).
- `ss2_mseq_tcov`: the main run's `track_coverage_score`.
- `ss2_mseq_dtrav`: the main run's `total_distance_traveled`, the path length in cm (the same definition as V1's `mseq_dtrav`).

Summed over all of the epoch/decoder's kept runs (computed and z-scored, but **not** used for significance):
- `ss2_sum_seq_len`: the total `n_member_bins` across all runs. This is the bin count behind `ss2_member_frac`, before dividing by the number of time bins.
- `ss2_sum_seq_tcov`: the total `track_coverage_score` across all runs. This is a plain sum, so overlapping runs can push it above 1.
- `ss2_sum_seq_dtrav`: the total `total_distance_traveled` across all runs, in cm.

Epochs and decoders with no runs stay at 0, and epochs that weren't decoded stay NaN, matching the existing zero-fill rule.

## Changes

1. **Metric names** (`SpatialSubsequenceExtraction`, around line 2907):
   - Add `SHUFFLE_V2_PRIMARY_METRIC_NAMES: ClassVar[List[str]] = ['ss2_mseq_len', 'ss2_mseq_tcov', 'ss2_mseq_dtrav']`.
   - Change `SHUFFLE_V2_METRIC_NAMES` to the primary list, then `['ss2_sum_seq_len', 'ss2_sum_seq_tcov', 'ss2_sum_seq_dtrav']`, then the six existing names. The zero-fill and z-scoring then cover all twelve.
2. **`compute_shuffle_v2_score_arrays`**: in the groupby loop, read `total_distance_traveled` and `start_t`, rank to get `main_idx`, and fill the three `ss2_mseq_*` arrays. Fill the three `ss2_sum_seq_*` arrays with `np.nansum`. Update the docstring.
3. **Real-score backfill** in [SequenceBasedComputations.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\ComputationFunctions\MultiContextComputationFunctions\SequenceBasedComputations.py): in `_ensure_real_score_arrays`, change the guard from `'ss2_max_span_cm' not in self.real_score_arrays` to `'ss2_mseq_len' not in ...`. Objects that already have the six old V2 metrics then also get the new real scores.
4. **Significance test** in [batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py), around line 6309:
   - Replace `list(SpatialSubsequenceExtraction.SHUFFLE_V2_METRIC_NAMES)` with `list(SpatialSubsequenceExtraction.SHUFFLE_V2_PRIMARY_METRIC_NAMES)`.
   - Update the docstring (line 6300) and the WARN text (line 6328) to say `ss2_mseq_*`. Because the test uses the primary list, the `ss2_sum_seq_*` metrics are left out automatically.
5. **Paper overlays** in [PhoDiba2023Paper.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py), line 117: add the three `ss2_mseq_*` and three `ss2_sum_seq_*` names to `SHUFFLE_TRANSFER_METRIC_NAMES`, keep the six existing names, and update the trailing comment. This list only controls which z-columns are carried into the overlays; it doesn't affect the significance test.

## Notes

- The V1 metrics and the six existing `ss2_*` columns don't change. Only the V2 part of the significance test changes, from six metrics to the three `ss2_mseq_*` metrics. The `ss2_sum_seq_*` metrics are z-scored but never tested.
- Existing shuffle pickles have no `ss2_mseq_*` values in their stored shuffles. The new z-columns appear only after shuffles are recomputed or appended. Until then the test finds no V2 columns and uses only the V1 metrics.
- No tests or smoke runs, per the workspace rules.