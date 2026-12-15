---
name: Fix ss2 shuffle metrics
overview: Align shuffle primary travel with displacement_cm and derive same_thresh_cm from long-track length inside compute_shuffle_v2_score_arrays so significance matches pipeline extraction and phenotype travel.
todos:
  - id: dtrav-displacement
    content: Switch ss2_mseq_dtrav / ss2_sum_seq_dtrav (+ main-run tiebreak) to |displacement_cm| and update docstring
    status: completed
  - id: same-thresh-track
    content: Derive same_thresh_cm as 0.05 * long_LR track length before extract_from_decoded_results
    status: completed
isProject: false
---

# Fix ss2_mseq_dtrav + shuffle same_thresh

Single edit site: [`heuristic_replay_scoring.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py) method `SpatialSubsequenceExtraction.compute_shuffle_v2_score_arrays` (~3898–3978).

## Decisions

- **(1) Travel metric:** `ss2_mseq_dtrav` / `ss2_sum_seq_dtrav` use `|displacement_cm|` (same geometry as phenotype `travel_cm`), not `total_distance_traveled` path length. Main-run tiebreak after `n_member_bins` also uses `|displacement_cm|` so ranking matches the scored value. Leave the CSV column `total_distance_traveled` unchanged.
- **(2) Threshold:** `same_thresh_cm = 0.05 * track_lengths['long_LR']` (fallback 214.0), matching [`_extract_spatial_subsequences_on_ripple_decodes`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) (~9566) and raw heuristic scoring (~6647).

## Code changes

In `compute_shuffle_v2_score_arrays`:

1. After `decoder_track_length_by_decoder = track_templates.get_track_length_dict()`, set:
   `same_thresh_cm = float(0.05 * float(decoder_track_length_by_decoder.get('long_LR', 214.0)))`
   and pass that into `extract_from_decoded_results(... same_thresh_cm=same_thresh_cm ...)` instead of `params['same_thresh_cm']`.

2. Replace the `dtrav = ... total_distance_traveled` reduction with `abs_disp_cm` (already loaded):
   - lexsort tie key: `_subfn_finite_rank(abs_disp_cm, larger_is_better=True)` instead of path-length `dtrav`
   - `ss2_mseq_dtrav[…] = abs_disp_cm[main_idx]` (0 if non-finite)
   - `ss2_sum_seq_dtrav[…] = nansum(abs_disp_cm)`

3. Update the method docstring to state: main-run travel is `|displacement_cm|`; `same_thresh_cm` is 5% of long-track length (not the hard-coded 10.7 default).

No other call sites need changes — `SequenceBasedComputations` already calls this method for real + shuffle arrays.

## After merge (user action)

Existing `ss2_*` in shuffled global pickles / `ripple_EpochScoreShuffle_df` CSVs were computed under the old definitions; recompute shuffle (`--phases 12` / continued_run) before trusting new significance.