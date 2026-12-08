---
name: Looser subseq thresholds
overview: Replace whole-event HeuristicThresholdFiltering subsequence filters with looser, overridable per-subsequence thresholds (defaults 2 / 3 / 0.1), where None skips that constraint.
todos:
  - id: outer-kwargs
    content: Add/optionalize outer subsequence threshold kwargs + None-safe parsing + docstring
    status: completed
  - id: helper-filter
    content: Apply looser optional thresholds in _subfn_build_PBE_epochs_from_subsequences_df; drop HeuristicThresholdFiltering
    status: completed
  - id: call-site
    content: Pass new threshold kwargs from completion function into helper
    status: completed
isProject: false
---

# Looser optional subsequence inclusion thresholds

## Locked decisions
- Stop reading `HeuristicThresholdFiltering.filter_thresholds_dict` (5 / 0.35) for subsequence promotion.
- Use looser subsequence defaults already sketched on the helper: `min_num_time_bins=2`, `subseq_len_ignoring_intrusions=3`, `subseq_track_coverage_score=0.1`.
- Each of those three may be `None` to skip that column’s constraint.
- Type fix: `subseq_track_coverage_score: Optional[float] = 0.1` (not `Optional[int]`).
- Expose the same three kwargs on the outer completion function (make existing `min_num_time_bins_for_subsequence_pbe` optional; add the two new ones) and pass them into `_subfn_build_PBE_epochs_from_subsequences_df`.

## Target
[`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py)
- Outer signature ~5873 + kwargs parsing ~5931
- Helper ~6021–6061 (filter body) + call ~6949

## Implementation

### 1. Outer kwargs
On `figures_export_pbe_4decoder_pseudo2D_concat_completion_function`:
- `min_num_time_bins_for_subsequence_pbe: Optional[int] = 2`
- `subseq_len_ignoring_intrusions: Optional[int] = 3`
- `subseq_track_coverage_score: Optional[float] = 0.1`

Parse like `required_min_percentage_of_active_cells`: preserve `None`; otherwise cast `int`/`float`. Update docstring to note subsequence thresholds are intentionally looser than whole-event `HeuristicThresholdFiltering` and that `None` disables each constraint.

### 2. Helper filter logic
In `_subfn_build_PBE_epochs_from_subsequences_df`:
- Keep helper kwargs: `min_num_time_bins`, `subseq_len_ignoring_intrusions`, `subseq_track_coverage_score` with the defaults above; put signature on one line if ≤400 chars.
- **Min bins:** if `min_num_time_bins is not None`, filter `len >= min_num_time_bins` (or duration fallback); else skip.
- **Length / coverage:** remove `HeuristicThresholdFiltering` import/usage. If column missing when a threshold is non-`None`, raise; if threshold is `None`, skip that check.
  - `subseq_len_ignoring_intrusions is not None` → `len_excluding_intrusions >= subseq_len_ignoring_intrusions`
  - `subseq_track_coverage_score is not None` → `track_coverage_score >= subseq_track_coverage_score`
- Drop unused `HeuristicThresholdFiltering` from the outer `@function_attributes` `uses=` list if the helper no longer imports it.

### 3. Call site
At ~6949 pass:
`min_num_time_bins=min_num_time_bins_for_subsequence_pbe`, `subseq_len_ignoring_intrusions=...`, `subseq_track_coverage_score=...` (no forced `int(...)` when value may be `None`).

## Files
- [`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) only
