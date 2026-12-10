---
name: SpatialSubsequence v2 extractor
overview: "Add an opt-in `algorithm='v2'` path to `SpatialSubsequenceExtraction` that fixes the per-decoder failures in the 2026-12-10 report (option A: jumps cut first, intrusions found from the local path, direction from the running extremum, stationarity in seconds, paper-style gates, one decoder per joint group). It also adds a spike-count gate and a pseudo2D mass-share gate. The batch exports v2 to its own CSV beside v1, so v1 outputs and shared heuristic code stay unchanged."
todos:
  - id: v2-core
    content: Add DEFAULT_SUBSEQUENCE_PARAMS_V2, new reason codes, SPATIAL_SUBSEQUENCE_COLUMNS_V2 and _v2_* classmethods (evidence gate, jump breaks, intrusions, hysteresis split, stationary-seconds trim, run gates, clique joint grouping, end_t clip)
    status: completed
  - id: v2-dispatch
    content: Add algorithm/spike_count/mass_share/**v2_kwargs dispatch to extract_spatial_subsequences, keeping v1 body and debug-dict contract
    status: completed
  - id: v2-batch-extract
    content: Extend extract_from_decoded_results with algorithm, pseudo2d_result and spkcount extraction; forward v2 args through save_steps_png
    status: completed
  - id: batch-wiring
    content: "Batch: early parent pseudo2D decode (reused for later pseudo2d_result and H5), v2 CSV export under (spatial_subsequences_v2_df), export_spatial_subsequences_v2 kwarg"
    status: completed
  - id: loader-adapter
    content: AcrossSessionResults loader/parser algorithm switch; pbe_traj_phenotypes adapter carries the new columns
    status: completed
  - id: compare
    content: Add SpatialSubsequenceExtraction.compare_algorithm_outputs(v1_df, v2_df) summary
    status: completed
isProject: false
---

# SpatialSubsequenceExtraction v2 (report option A, steps 1-7)

## Context
- Claude's earlier run only explored the code; none of the v2 code was written. The uncommitted edits in `heuristic_replay_scoring.py` are unrelated plot-row changes and stay as they are.
- v2 is a **separate code path inside `SpatialSubsequenceExtraction`** ([heuristic_replay_scoring.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py), class at ~L2584).
  - It does **not** call or modify `SubsequencesPartitioningResult`. Raw heuristic metrics, shuffle nulls, saved pickles and existing tests keep their current behaviour.
- Your thresholds stay as they are: `same_thresh_cm=10.7`, `max_jump_distance_cm=60`, `max_ignore_bins=2`, `max_bridge_bins=2`, `min_moving_bins=3`.

## v2 per-epoch pipeline

```mermaid
flowchart LR
    pliGate["PLI gate"] --> evGate["Evidence gate: spikes, active cells, pseudo2D mass share"]
    evGate --> bridge["Bridge holes up to max_bridge_bins"]
    bridge --> jumps["Hard break on jump or speed"]
    jumps --> intr["Intrusions vs local running median"]
    intr --> jumps2["Re-check jumps after intrusion removal"]
    jumps2 --> mono["Monotone split with hysteresis"]
    mono --> stat["Stationary trim in seconds"]
    stat --> gates["Run gates: displacement, duration, n bins, linear-fit R"]
    gates --> joint["Joint grouping: pairwise overlap, one run per decoder"]
```

Each step below becomes a private `@classmethod` named `_v2_*`, with single-use helpers nested as `_subfn_*`. The comment in parentheses is the report failure mode the step fixes.
1. **Evidence gate (F1, F2).** A bin is kept only if it passes PLI and also meets `min_spikes_per_bin`, `min_active_cells_per_bin` (computed from `spkcount`) and `min_mass_share` (per-decoder share of the pseudo2D posterior `P[:, c, t].sum(0)`). Missing inputs skip that test: clusterless decoders have no usable count matrix, and some calls have no pseudo2D. New reason codes: `'spk'`, `'mass'`.
2. **Hard breaks (F8, F11).** After bridging (`_finite_segments`, reused unchanged), split wherever `|dx| > max_jump_distance_cm` or `|dx|/dt > max_speed_cm_per_s`, using real `dt` across bridged holes. This applies to every piece and fills `jump_splits_by_decoder` as `(abs_bin, delta_cm)`.
3. **Intrusions (F8-F10).** Up to `max_ignore_bins` consecutive bins whose distance from the running median of their neighbours is more than `same_thresh_cm` are marked `'intr'` and NaN-ed. Longer deviations are left for the jump split. Step 2 then runs again.
4. **Monotone split with hysteresis (F5-F7).** Track the running max or min. When the position retreats more than `same_thresh_cm` from it, split at the extremum. The direction is undecided until the position has moved more than `same_thresh_cm` from the start.
5. **Stationary trim in seconds (F3, F4).** Remove stretches whose position range is at most `same_thresh_cm` and whose duration is at least `max_stationary_duration_s` (default 0.1 s, equal to v1's 4 bins at 25 ms). This runs after bridging, so a single bin that fails the gate no longer lets a dwell escape.
6. **Run gates (F13).** `n_member_bins >= min_moving_bins`, `displacement_cm >= min_displacement_cm` (25), `duration_s >= min_duration_s` (0.06), and `|linear_fit_r| >= min_abs_linear_fit_r` (0.5, from `np.corrcoef(t, x)` on member bins). New reason codes: `'disp'`, `'dur'`, `'fit'`. `'short'` stays.
7. **Joint grouping (F14-F16).** Deterministic greedy clique:
   - Runs are sorted by length (descending), then start, then decoder.
   - A run joins a group only if it overlaps every member by at least `min_joint_overlap_frac` (0.5) of the longer run's duration, and its decoder is not already in the group.
   - `redundant` pairs are those whose MAP paths over the overlap have Pearson r >= `redundant_map_corr` (0.8). They produce `n_decoders_in_joint_nonredundant`.
8. **Output (F12, F17).** `end_t` is clipped to `parent_epoch_stop`, and coverage is computed directly as member range / track length.
   - New `SPATIAL_SUBSEQUENCE_COLUMNS_V2` = v1 columns + `displacement_cm`, `duration_s`, `linear_fit_r`, `mean_mass_share`, `mean_active_cells`, `n_decoders_in_joint_nonredundant`, `algorithm`.
   - `total_distance_traveled` stays path length so existing consumers read the same meaning.

**Debug-dict contract.** Keep every key `save_steps_png` and the epoch browser read, with the same shapes: bool `stationary_by_decoder` and `intrusion_by_decoder` of length `n_t`, and a NaN-gated map. Add `evidence_by_decoder` (spikes, active cells, mass share).

## API changes ([heuristic_replay_scoring.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py))
- `DEFAULT_SUBSEQUENCE_PARAMS_V2` (a class var) holds the new keys above. `BIN_REASON_DESCRIPTIONS` gains the new codes.
- `extract_spatial_subsequences` gets `algorithm: str = 'v1'`, `spike_count_by_decoder=None`, `mass_share_by_decoder=None` and `**v2_kwargs`.
  - `'v2'` dispatches to a new `_extract_spatial_subsequences_v2`.
  - The v1 body is untouched; v1 warns if it receives unknown `v2_kwargs`. Accepting `**v2_kwargs` also stops the epoch browser's `**active_params` TypeError.
- `extract_from_decoded_results` gets `algorithm='v1'`, `pseudo2d_result=None`, `pseudo2d_decoder_names=None` and `v2_params=None`. Per epoch it builds:
  - spike counts from `dec_res.spkcount[ei]`, used only if it is a 2D numeric array with `n_t` columns;
  - mass share from `pseudo2d_result.p_x_given_n_list[ei]` with shape `(n_x, 4, n_t)`, mapping the context axis by decoder name.
- `save_steps_png` forwards `algorithm` and the v2 inputs and picks panel titles for v2, so the explainer PNG matches the CSV.
- New `@classmethod compare_algorithm_outputs(v1_df, v2_df)` returns per-session runs per PBE, the concurrency fractions (n decoders 2/3/4, raw and non-redundant), and median displacement and duration.

## Batch wiring ([batch_user_completion_helpers.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py))
- Right after the parent 1D decodes (~L7154), decode `parent_pseudo2d_result` once on the parent `pbe_filter_epochs` when `export_spatial_subsequences` is set.
  - Reuse it at ~L7424 when the epochs were not replaced.
  - Reuse it in the H5 branch (~L7430-7436) in place of the parent re-decode.
- After the v1 CSV export (~L7244), add a v2 try/except block. It writes `(spatial_subsequences_v2_df)_tbin-{tbin}.csv` and records `callback_outputs['spatial_subsequences_v2_csv_path']`.
- New recipe kwarg `export_spatial_subsequences_v2: bool = True` is popped next to `export_spatial_subsequences` (~L6002).

## Loading and analysis
- [AcrossSessionResults.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/AcrossSessionResults.py):
  - `load_spatial_subsequences_csvs(..., algorithm='v1')` switches the glob identifier and the empty-frame columns.
  - `parse_spatial_subsequences_filename` accepts both identifiers in its regexes (L5813, L5825).
  - The new numeric columns are added to the coercion list (L5888).
- [pbe_traj_phenotypes.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/pbe_traj_phenotypes.py): `runs_from_spatial_subsequences_df` (L89) carries `displacement_cm` and `n_decoders_in_joint_nonredundant` through when present. Gating logic is unchanged. This file already has unrelated uncommitted edits; make minimal additions only.

## Out of scope
- No changes to `SubsequencesPartitioningResult` or the raw-metric bugs Claude found (lambda capture in `total_distance_traveled`, track length in `track_coverage_score`).
- No per-run circular-shuffle p.
- No tests run unless you ask.
- Log the design decision with projectmem `add_decision` after implementation.