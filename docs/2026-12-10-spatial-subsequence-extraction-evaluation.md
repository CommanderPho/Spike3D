
# Evaluation: SpatialSubsequenceExtraction heuristic (2026-12-10)

> **Status (later on 2026-12-10):** Option A has been implemented as `algorithm='v2'`. v1 is unchanged. See [2026-12-10-spatial-subsequence-v2.md](2026-12-10-spatial-subsequence-v2.md) for how v2 works and which failure modes it fixes, with v1-vs-v2 figures. The raw `SubsequencesPartitioningResult` partition also fixes F6 and F8–F11, behind a legacy switch.

Target: `pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py`,
class `SpatialSubsequenceExtraction` (`extract_spatial_subsequences`, `_mask_long_stationary_runs`, `_finite_segments`,
`_runs_for_decoder`, `_joint_merge_runs`) plus the `SubsequencesPartitioningResult` it calls
(`partition_subsequences_ignoring_repeated_similar_positions`, `merge_over_ignored_intrusions`,
`new_simple_split_main_subsequence_on_max_jump_distance`). PLI gate: `PositionLikePosteriorScoring.calculate_pli_1d_scores_stack`
(SpecificResults/PendingNotebookCode.py). Its output `(spatial_subsequences_df)` feeds `pbe_traj_phenotypes.py`
(phenotypes and the Mou & Ji 2026 multi-template analysis).

Verification: synthetic one-hot posteriors (x_edges = linspace(37, 253, 57), 25 ms bins, default params
same_thresh_cm=10.7, max_jump=60, max_ignore=2, max_stationary=4, min_moving=3, max_bridge=2) via a scratch script
(`probe_subseq.py`, a throwaway scratch script, not committed). No repo changes were made. Status at writing: report delivered,
user had NOT yet approved implementing option A.

## Failure modes

| # | Stage | Case | What happens | Confirmed |
|---|---|---|---|---|
| F1 | Input/PLI | Same spikes decoded by LR and RL (or Long/Short) | Each decoder is decoded and normalized independently (batch_user_completion_helpers.py ~L7150: `a_decoder.decode_specific_epochs` per decoder), so decoders never compete. Shared-cell decoders look sharp together and are reported as concurrent (dRE). Explains flow q>=0 giving ~30% qRE. | yes (case 8) |
| F2 | PLI gate | Bins with 1–2 spikes | PLI scores posterior shape, not evidence; a single-cell bin is very sharp and passes. No spike-count / active-cell gate. | reasoning |
| F3 | Stationary mask | Real slow trajectory | >4 bins within 10.7 cm of anchor -> NaN. At 25 ms bins anything slower than ~1.1 m/s vanishes; at 75 ms ~0.36 m/s. Thresholds are in bins, not seconds. | yes (cases 2, 5c) |
| F4 | Stationary mask | Dwell interrupted by one non-PL bin | Anchor scan stops at NaN, dwell escapes the mask, hole bridging reassembles it. | reasoning |
| F5 | Partition | Staircase: 4-bin plateau, step, 4-bin plateau... | Accepted as one continuous run (58 cm) — the fragmented/jumpy pattern a replay classifier would reject. | yes (case 3) |
| F6 | Partition | Up 40 cm then down 49 cm in 7 cm steps | Steps < same_thresh never split: one run, direction -1, travel 85 cm (path length of both legs). Direction and distance wrong. | yes (case 5b) |
| F7 | Partition | Steps near threshold | Depends on 3.86 cm position-bin quantization: 10 cm step snaps to 11.6 cm and splits; 7 cm doesn't. | yes (5 vs 5b) |
| F8 | Intrusion merge | One-bin flicker in the direction of travel | No direction change, so the flicker joins the left flank; the bridge jump check then measures from the flicker and fails. Case 6b drops the 155–185 continuation; case 6 emits a run containing a 90 cm jump. | yes (6, 6b) |
| F9 | Intrusion merge | Two intrusions in one trajectory | Single pass, immediate neighbours only: one trajectory -> two runs of the same decoder; joint merge then starts a new group (phenotype changes). | yes (case 6) |
| F10 | Intrusion labels | Short real piece at a run edge | `is_intrusion` = any pre-merge piece <=2 bins, bridged or not; excluded from travel/coverage. | code reading |
| F11 | Jump enforcement | >60 cm jump in a non-longest subsequence | `new_simple_split_main_subsequence_on_max_jump_distance` splits only the main (longest) subsequence, but `_runs_for_decoder` emits every subsequence, so the jump survives. | yes (case 4: 95 cm jump, travel 127) |
| F12 | Metrics | Jitter / jumps | `total_distance_traveled` is path length, not displacement; jitter inflates it. | code reading |
| F13 | Gates | Any 3 bins spanning ~22 cm | Accepted; no per-run chance calibration; thresholds bin-size dependent. | code reading |
| F14 | Joint merge | a overlaps b, b overlaps c, a/c disjoint | Single-linkage chaining: one joint, `n_decoders_in_joint=3` — measures chaining, not concurrency. | yes (case 7) |
| F15 | Joint merge | Second run of same decoder while others still open | New group starts; still-overlapping runs stranded in old group; ties broken alphabetically -> order dependent. | code reading |
| F16 | Joint merge | — | Docstring says merge "when no decoder would then contain two directions"; code checks only same-decoder. | code reading |
| F17 | Output | Last bin past PBE stop | `end_t` is a bin edge -> `coverage_frac` > 1 seen in the Figure S2 analogue. | observed |

## Order of operations
Current: PLI gate -> stationary mask -> bridge holes -> direction split -> intrusion merge -> jump split (main only) -> gates -> joint merge.
Problems:
- Jumps are hard breaks: cut them first, on every piece, before direction/intrusion logic (F8, F11).
- Stationarity should be a speed test over a time window after bridging, not anchor runs on the gated MAP before it (F3, F4).
- Intrusions should be defined relative to the local path, not "short piece between direction changes" (F8–F10).
- Direction should use hysteresis from the running extremum, not per-step sign (F6, F7).
- Cross-decoder grouping last, with pairwise overlap, plus a same-content check before calling concurrency (F1, F14, F15).

## Redesign options
**A (recommended first): rewrite the per-decoder pass**, behind `algorithm='v2'` so existing CSVs stay reproducible; keep reason codes/debug plots.
1. Evidence gate: PLI + min spike count / active cells per bin. For concurrency, use per-decoder mass share of the joint (pseudo2D) posterior (>= tau) instead of independently normalized posteriors (fixes F1).
2. Hard breaks across bridged holes where |dx| > max jump or implied speed > limit.
3. Intrusions: up to `max_ignore` bins deviating from a robust local line fit.
4. Monotone runs: split at the extremum when position retreats > same_thresh from the running max/min.
5. Stationary trimming: speed < v_min for >= T ms (seconds and m/s, not bins).
6. Run gates in paper terms: displacement >= 25 cm, duration >= 60 ms, linear-fit |R| >= 0.5; optional per-run circular-shuffle p.
7. Joint grouping: pair runs with overlap >= x% of the longer run (paper definition), concurrency by time sweep; flag "redundant" concurrency when decoders share cells and MAP paths correlate.
**B: dynamic-programming path fitting** — per PBE x decoder, piecewise-linear path maximizing summed log posterior with per-segment penalty and speed limit; segments = runs. Handles flickers, slow replays, jumps, drift in one objective.
**C: state-space classifier** (continuous / fragmented / stationary, Denovellis et al. 2021), ideally jointly over the 4 decoders as a discrete state (gives decoder competition for F1). Most work; needs per-bin likelihoods.

Recommended path: A (steps 1–7), re-export GL, compare v1 vs v2 rates; calibrate concurrency with runs from cell-ID-shuffled decodes (the multi-template analysis's `chance_runs_df`).

Open questions at writing: does `DecodedFilterEpochsResult` expose per-bin spike counts (needed for step 1)? Should F8/F11/F14 bug fixes also go into v1 (changes existing CSVs)? Keep the synthetic cases as checks (only if user asks for tests )?

**Why this matters:** these failure modes bias the spatial_pli / flow run outputs (especially concurrency: dRE/tRE/qRE, `n_decoders_in_joint`, traj phenotypes) that feed the Mou & Ji 2026-style analysis in `pbe_traj_phenotypes.py`.
**How to use this report:** check this report before modifying the subsequence extractor or interpreting concurrency results; verify that line references and function names still exist, since the code may have changed since 2026-12-10.
