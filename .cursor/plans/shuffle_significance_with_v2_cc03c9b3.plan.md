---
name: Shuffle significance with v2
overview: Score each cell-identity shuffle (and the real decode) with SpatialSubsequenceExtraction algorithm='v2', reduce its runs to per-(epoch, decoder) scalars, and include the resulting `*_z` columns in the default heuristic-shuffle significance test, alongside the existing v1-era heuristic metrics.
todos:
  - id: v2-arrays
    content: Add SpatialSubsequenceExtraction.compute_shuffle_v2_score_arrays + SHUFFLE_V2_METRIC_NAMES in heuristic_replay_scoring.py
    status: completed
  - id: wire-shuffle
    content: Add enable_spatial_v2_shuffle_scoring field/kwargs; call v2 arrays in _shuffle_and_decode_scores and _ensure_real_score_arrays; timing key
    status: completed
  - id: passthrough
    content: Thread flag through compute_shuffles, perform_epoch_score_shuffle_analysis, batch helper call sites
    status: completed
  - id: significance
    content: Add v2 metric names to batch significance heuristic_metric_names and PhoDiba2023Paper SHUFFLE_TRANSFER_METRIC_NAMES
    status: completed
isProject: false
---

# Use SpatialSubsequenceExtraction v2 in shuffle significance

## Where things are now

- `DecodedEpochScoreShuffle._shuffle_and_decode_scores` in [SequenceBasedComputations.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Pipeline\Stages\ComputationFunctions\MultiContextComputationFunctions\SequenceBasedComputations.py) (around lines 1236-1240) calls `HeuristicReplayScoring.compute_shuffle_heuristic_score_arrays` once per shuffle. That method returns `{metric: (n_epochs, n_decoders)}` arrays built from `SubsequencesPartitioningResult` (mseq_tcov, forwardicity, ...).
- `_ensure_real_score_arrays` (around line 784) computes the same metrics on the real decode, but only when `'travel'` is missing.
- The z-score and dataframe builders (`build_all_shuffles_dataframes`, the stats loop around line 575) iterate over **every** key in the score dicts. New metric keys therefore get `{metric}_z_{decoder}` and `best_overall_{metric}_z` columns with no other changes.
- Significance consumers hard-code the heuristic metric names: `heuristic_metric_names` in [batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) (around line 6308), and `SHUFFLE_TRANSFER_METRIC_NAMES` in [PhoDiba2023Paper.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (line 116).

```mermaid
flowchart LR
    shuffleDecode["shuffle decode (4 x 1D)"] --> v1Arrays["compute_shuffle_heuristic_score_arrays (existing)"]
    shuffleDecode --> v2Arrays["compute_shuffle_v2_score_arrays (new)"]
    v1Arrays --> scoreDict["a_shuffle_score_arrays"]
    v2Arrays --> scoreDict
    scoreDict --> zCols["metric_z_decoder / best_overall_metric_z"]
    zCols --> sigTest["abs z >= thresh significance"]
```

## Changes

### 1. New classmethod `SpatialSubsequenceExtraction.compute_shuffle_v2_score_arrays`

This goes in [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py), next to `extract_from_decoded_results` (around line 3740).

- Signature: `def compute_shuffle_v2_score_arrays(cls, track_templates, a_decoded_filter_epochs_decoder_result_dict, decoder_names=None, v2_params=None) -> Dict[str, NDArray]:`
- It calls the existing `cls.extract_from_decoded_results(..., algorithm='v2', pseudo2d_result=None, v2_params=v2_params)` with these inputs:
  - parameters from `DEFAULT_SUBSEQUENCE_PARAMS` (same_thresh_cm=10.7, ...);
  - `x_edges_by_decoder` taken from each decoder's `xbin`;
  - `decoder_track_length_by_decoder` from `track_templates.get_track_length_dict()`;
  - `parent_epochs_df` taken from the first result's `filter_epochs`.
- It reduces the v2 runs table to `(n_epochs, n_decoders)` arrays, all prefixed `ss2_` so they cannot collide with the existing names:
  - `ss2_n_runs`: the number of kept runs.
  - `ss2_member_frac`: the sum of `n_member_bins` divided by the epoch's number of time bins.
  - `ss2_max_span_cm`: the maximum `span_cm`.
  - `ss2_max_abs_displacement_cm`: the maximum of `abs(displacement_cm)`.
  - `ss2_max_coverage`: the maximum `track_coverage_score`.
  - `ss2_max_abs_linear_fit_r`: the maximum of `abs(linear_fit_r)`.
- Epochs and decoders with no runs are filled with **0, not NaN**. Shuffles often produce no runs, and NaN-filling them would bias the null distribution and leave the z-score undefined. NaN is kept only for epochs that could not be decoded.
- The metric names live on a `ClassVar` named `SHUFFLE_V2_METRIC_NAMES`, so the consumers can import them instead of re-listing them.

### 2. Wire it into `DecodedEpochScoreShuffle` (SequenceBasedComputations.py)

- Add a field `enable_spatial_v2_shuffle_scoring: bool = serialized_attribute_field(default=True, ...)` and default it to True in `__setstate__` (around line 1991, the same pattern as `enable_heuristic_shuffle_scoring`).
- In `_shuffle_and_decode_scores`, add a kwarg `enable_spatial_v2_shuffle_scoring: bool=True`. After the existing heuristic block, call the new classmethod and `update` `a_shuffle_score_arrays`. Add a `'spatial_v2'` timing component to both `timing_component_keys` lists.
- In `_ensure_real_score_arrays`, add a separate guard `if self.enable_spatial_v2_shuffle_scoring and ('ss2_max_span_cm' not in self.real_score_arrays)`, so that already-pickled shuffle objects also get real v2 scores.
- Pass the flag through `compute_shuffles(...)` and `perform_epoch_score_shuffle_analysis(...)` / `perform_wcorr_shuffle_analysis(...)` (default True). Also pass it through the `batch_user_completion_helpers.py` call sites around lines 1558-1655, and the two `computation_kwargs_list` dicts in [batch_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_completion_helpers.py) (lines 286 and 377).

### 3. Include v2 in the default significance test

- In `batch_user_completion_helpers.py` (around line 6308), extend `heuristic_metric_names` with `SpatialSubsequenceExtraction.SHUFFLE_V2_METRIC_NAMES`, and update the docstring and WARN text to mention v2. The test is unchanged: an event is significant if any available `|z| >= shuffle_z_thresh`.
- In `PhoDiba2023Paper.py`, append the v2 names to `SHUFFLE_TRANSFER_METRIC_NAMES` so the overlays receive `ss2_*_z` and `best_overall_ss2_*_z`.

## Notes

- Existing v1-era heuristic metrics and columns are unchanged, so existing exports stay reproducible. The v2 metrics are added alongside them.
- Shuffle runtime increases by one v2 extraction per shuffle per epoch. The new `'spatial_v2'` timing line will show the cost.
- Existing shuffle pickles have no `ss2_*` metrics in their stored shuffles, so their v2 z-columns appear only after new shuffles are computed (`drop_previous_result_and_compute_fresh=True`, or by appending shuffles).
- Per the workspace rules, no tests or smoke runs will be executed unless you ask.