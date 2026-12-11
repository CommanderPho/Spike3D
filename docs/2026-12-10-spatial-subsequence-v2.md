# Spatial subsequence extraction v2 (2026-12-10)

`SpatialSubsequenceExtraction.extract_spatial_subsequences(..., algorithm='v2')` finds position-like trajectories ("runs") in each decoder's 1D posterior for one PBE, then groups concurrent runs across decoders into joint subsequences. It responds to the failure modes F1–F17 in [2026-12-10-spatial-subsequence-extraction-evaluation.md](2026-12-10-spatial-subsequence-extraction-evaluation.md).

v2 keeps v1's eleven parameters, their meanings and their values: `same_thresh_cm=10.7`, `max_jump_distance_cm=60`, `max_ignore_bins=2`, `max_stationary_bins=4`, `min_moving_bins=3`, `max_bridge_bins=2`, PLI cutoff 0.55, `w_sharpness=0.4`, `w_locality=0.6`, sigma 0.20 and noise 0.02. Every gate v2 adds is optional and off (`None`) by default. v2 still reports the values those gates would test, per run.

v1 (`algorithm='v1'`, the default) is unchanged and gives the same output as before.

Code: `pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py`, in `SpatialSubsequenceExtraction._extract_spatial_subsequences_v2`, `_v2_runs_for_decoder` and `_v2_joint_group_runs`. The module-level helpers `detect_off_path_intrusions` and `hysteresis_monotone_legs` are shared with the raw heuristic partition (see [Raw heuristic metrics](#raw-heuristic-metrics-subsequencespartitioningresult)).

Figures: `docs/figures/2026-12-10_subsequence_v2/`. To regenerate them, run `.venv/Scripts/python.exe docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_figures.py` from the Spike3D folder. All epochs in the figures are synthetic: one-hot posteriors on a 56-bin, 37–253 cm track with 25 ms bins.

## How v2 finds subsequences, step by step

Steps 1–7 run separately for each decoder. Steps 8–9 combine the decoders. Figure 3 shows steps 1–7 on one synthetic trace. Its last row shows the per-bin reason code that `debug['reason_by_decoder']` returns.

![v2 steps on one synthetic trace](figures/2026-12-10_subsequence_v2/fig3_v2_step_by_step.png)

**Inputs, per decoder:**
- the posterior, `(n_pos, n_t)`;
- the position-bin edges in cm;
- the time-bin edges (`n_t + 1`).

**Optional inputs:**
- spike counts, `(n_neurons, n_t)`;
- the decoder's share of the jointly normalized pseudo2D posterior, `(n_t,)`.

The batch export passes both optional inputs: spike counts from `DecodedFilterEpochsResult.spkcount`, and the share from the pseudo2D result it decodes on the same PBEs.

### 1. PLI gate, plus optional evidence gates

Each time bin gets its MAP position and its PLI score, `0.4 × sharpness + 0.6 × locality`, from `PositionLikePosteriorScoring.calculate_pli_1d_scores_stack`. A bin scoring below 0.55 becomes a hole (NaN). Its code is `pli`.

Optional evidence gates (all off by default):
- `min_spikes_per_bin` and `min_active_cells_per_bin` turn a bin into a hole (code `spk`) when it has too few spikes or active cells.
- `min_mass_share` does the same (code `mass`) when the decoder's share of the pseudo2D posterior is below the threshold.

A missing input passes its gate. The evidence itself is always reported as `mean_active_cells` and `mean_mass_share`.

### 2. Bridge short holes into segments

A hole of at most `max_bridge_bins` (2) bins is bridged, so the bins on either side stay in one segment. A longer gap starts a new segment. This step is the same as in v1. Bridged holes that end up inside a kept run are counted as intrusions (step 7).

### 3. Set aside off-path flickers

A run of at most `max_ignore_bins` (2) interior bins is a flicker when all of these hold:

1. **The neighbours agree.** A straight line through up to 3 bins on each side, fitted against time, passes within `same_thresh_cm` of each of those bins.
2. **The run is off the path.** Every bin in the run is more than `same_thresh_cm` from that line. It is also that far from the straight line between its two nearest neighbours.
3. **The run doesn't continue either side.** No bin in the run lies within `same_thresh_cm` of the line through the left neighbours extended forward, or through the right neighbours extended backward. This keeps a real turnaround peak or a step in a staircase.

Other rules:
- The first and last bins of a segment are never flickers.
- Shorter runs are tested first, left to right.
- A bin already flagged is not used as a neighbour, so several flickers in one trajectory are all found. This fixes F8 and F9.
- Flickers are removed from the path before steps 4–6, so a flicker can't break a run, start a direction change or hide a jump.
- A flicker inside a kept run is reported as an intrusion (code `intr`); one outside any run gets code `flick`.

### 4. Split at jumps

The remaining bins are split wherever two consecutive bins are more than `max_jump_distance_cm` (60 cm) apart. Because flickers are already gone, the jump is measured between bins that are really on the path, including across a bridged hole.

v2 applies this to every piece, not only the longest one (fixes F11). With the optional `max_speed_cm_per_s`, v2 also splits where `|Δx| / Δt` is too high, using the real Δt across holes.

The splits are recorded in `debug['jump_splits_by_decoder']`.

### 5. Remove stationary stretches

From each bin, v2 extends a stretch while the stretch's range (max − min) stays at most `same_thresh_cm`. If the stretch lasts longer than the stationary limit, its bins are removed (code `stat`) and the piece is cut there.
- **The limit is a duration:** `max_stationary_bins × bin width`, which is 4 × 25 ms = 100 ms in the figures. It therefore means the same at any bin size. Set `max_stationary_duration_s` to override it.
- **Duration is measured between bin edges,** so bridged holes inside a dwell count toward it (fixes F4).
- **v1 used a different test:** "within `same_thresh_cm` of the first bin", which allows a range of up to 2 × `same_thresh_cm`.

This step runs before the direction split, so a dwell at a turnaround can't merge two legs.

### 6. Split into direction legs by hysteresis

`hysteresis_monotone_legs` splits each piece at its turning points (fixes F6).

1. **Undecided until it moves.** A leg starts undecided. Once the range of positions seen exceeds `same_thresh_cm`, the direction is set: up if the newest bin is the new maximum, down if it is the new minimum.
2. **The leg starts at the opposite extremum.** On ties, the earliest bin wins, so a run that leaves a plateau starts at the plateau's first bin. Any bins before that extremum moved less than `same_thresh_cm`. They form a direction-0 piece, which step 7 rejects.
3. **The leg ends at its running extremum** once the path has retreated more than `same_thresh_cm` from it. The retreat is accumulated, so a slow reversal made of steps smaller than `same_thresh_cm` still splits. v1 compared single steps, so it could not split one.
4. **The turning-point bin belongs to the leg that reached it.** The next leg starts on the following bin and measures its range from the turning point, so a clear reversal sets its direction immediately.

### 7. Run gates

Each leg is tested in this order. The first failure gives its code:

| Code | Test | Default |
|---|---|---|
| `short` | fewer than `min_moving_bins` (3) bins | on |
| `trv` | span (max − min) ≤ `same_thresh_cm`; v1 tested path length, which jitter inflates | on |
| `dur` | duration < `min_duration_s` | off |
| `disp` | net displacement < `min_displacement_cm` | off |
| `fit` | \|linear-fit r\| < `min_abs_linear_fit_r` | off |

In a leg that passes:
- its bins get code `kept`;
- every bin between its first and last bin that is not a member is an intrusion, code `intr`: a bridged PLI or evidence hole, or a flicker;
- `end_t` is clipped to the PBE stop (fixes F17).

### 8. Group concurrent runs across decoders

Two runs of different decoders are concurrent when their bin ranges overlap or are separated by at most `max_bridge_bins` bins. This is v1's joining distance. The optional `min_joint_overlap_frac` also requires them to overlap by that fraction of the shorter run.

v2 builds groups greedily, longest run first:
1. Each unassigned run starts a group.
2. A candidate joins only if it is concurrent with every member already in the group, and its decoder is not in the group yet.
3. Ties go to the earlier start, then the decoder name.

Every run lands in exactly one group, and groups are numbered in time order. Requiring concurrency with all members stops chaining (fixes F14). Allowing one run per decoder means a decoder never contributes two directions to one joint (F16). Order dependence no longer strands runs (F15).

### 9. Flag redundant decoders

Decoders that share cells, such as LR and RL, can decode the same content twice (F1). Within a group, members are checked longest first. A member is redundant when its MAP is within `same_thresh_cm` on average of an already-counted member's MAP, over at least `min_moving_bins` shared member bins. Its `redundant_with` names that member's decoder.

`n_decoders_in_joint` still counts every decoder in the group. `n_decoders_in_joint_nonredundant` counts only the non-redundant ones.

## v1 vs v2 on synthetic epochs

![v1 vs v2, single decoder](figures/2026-12-10_subsequence_v2/fig1_v1_vs_v2_single_decoder.png)

| Case | v1 | v2 |
|---|---|---|
| A. Ramp with two 1-bin flickers | two runs; one ends on the 230 cm flicker; 5 bins dropped | one 12-bin run, 2 intrusions |
| B. Slow out-and-back (6–8 cm/bin) | nothing; the anchor-based stationary rule eats the turn | outbound and return legs |
| C. 95 cm jump in a short piece | a run across the jump (127 cm "travel") | jump split; the 2 bins before it and the 2-bin dip after it are too short |
| D. Dwell, then ramp | dwell removed, ramp kept | same |
| E. Clean out-and-back | two legs | same two legs, plus displacement, duration, speed and r |

![v1 vs v2, joint grouping](figures/2026-12-10_subsequence_v2/fig2_v1_vs_v2_joint_grouping.png)

| Case | v1 | v2 |
|---|---|---|
| F. a–b overlap, b–c overlap, a and c 4 bins apart | one joint of 3 decoders | {a, b} and {c} |
| G. Same path on long_LR and long_RL | 2 decoders | 2 decoders, 1 non-redundant (`redundant_with = long_LR`) |
| H. Four decoders, two events | joints of 3 and 2 | same joints; event 1 has 2 non-redundant decoders |

What v2 doesn't change, by design (these depend on your parameters):
- **Staircases are still one run** (F5): 4-bin plateaus are not longer than `max_stationary_bins`.
- **Movement slower than about `same_thresh_cm` per 100 ms is still stationary** (F3).
- **Position-bin quantization near `same_thresh_cm` still decides some splits** (F7).
- **There is no per-run shuffle p-value** (F13).

The optional gates (`min_abs_linear_fit_r`, `min_displacement_cm`, `min_duration_s`) exist if you want to reject staircases or short runs later.

## Output

One row per run that is in a joint. `algorithm='v2'` returns v1's columns, with the same meanings unless noted, followed by:

| Column | Meaning |
|---|---|
| `displacement_cm` | \|last − first\| member MAP |
| `span_cm` | max − min member MAP |
| `duration_s` | `end_t − start_t` (first bin's start edge to last bin's stop edge, clipped to the PBE) |
| `speed_cm_per_s` | `displacement_cm / duration_s` |
| `linear_fit_r` | Pearson r of member MAP against bin-center time (NaN for fewer than 3 bins or no variance) |
| `max_step_cm` | largest \|Δx\| between consecutive members |
| `mean_pli_score`, `mean_mass_share`, `mean_active_cells` | means over member bins (NaN when the input is missing) |
| `n_decoders_in_joint_nonredundant` | decoders in the joint that are not redundant (step 9) |
| `redundant_with` | decoder this run duplicates, or empty |
| `algorithm` | `'v2'` |

The v1 columns differ as follows in v2:
- `total_distance_traveled` is the path length over member bins only.
- `track_coverage_score` is `span_cm` divided by the decoder's track length.
- `n_intrusion_bins` counts holes and flickers inside the run.

`return_debug=True` returns v1's debug keys, with v2 meanings, plus:
- `evidence_by_decoder`
- `flick_by_decoder`
- `runs` (every kept run, before grouping)
- `params['resolved_max_stationary_duration_s']`

## Running it

**One epoch:**

```python
from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
df, debug = SpatialSubsequenceExtraction.extract_spatial_subsequences(posterior_by_decoder, x_edges_by_decoder, time_bin_edges, parent_epoch_start, parent_epoch_stop,
    algorithm='v2', spike_count_by_decoder=None, mass_share_by_decoder=None, return_debug=True)  # optional gates go here too, e.g. min_abs_linear_fit_r=0.5
```

**Batch (GL):**
- `figures_export_pbe_4decoder_pseudo2D_concat_completion_function` writes the v2 CSV `(spatial_subsequences_v2_df)_tbin-…` next to the v1 CSV, when `export_spatial_subsequences=True` and `export_spatial_subsequences_v2=True`. Both default to True.
- It also writes a v2 dual-cmap figure, and a v1-vs-v2 comparison figure from `save_v1_v2_comparison_dual_cmap_png`.
- To turn optional gates on, pass `spatial_subsequences_v2_params={...}`.

**Across sessions:**

```python
v1_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v1')
v2_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v2')
SpatialSubsequenceExtraction.compare_algorithm_outputs(v1_df, v2_df)  # runs per PBE, joint-size fractions, median displacement / duration
```

**Epoch browser:** `build_epoch_browser_widget` recomputes a v2 table with v2 automatically. You can also force it with `subsequence_params={'algorithm': 'v2', ...}`. The legend shows whichever v2-only reason codes occur in the epoch, and the parameter strip lists any optional gates that are on.

## Raw heuristic metrics (`SubsequencesPartitioningResult`)

The raw `mseq_*` / `HeuristicScoresTuple` scores, their shuffle nulls (`compute_shuffle_scalar_scores`) and `ripple_subsequences_df` had the same bugs. They now use the same helpers by default.

**Partition changes:**
- **Flickers** (F8, F9): found with `detect_off_path_intrusions`.
- **Direction splits** (F6): made with `hysteresis_monotone_legs`.
- **Bridge jump check:** measured between the bins on the path, not from a flicker.
- **`max_jump_distance_cm`** (F11): enforced on every subsequence.
- **`is_intrusion`** (F10): marks only bins that were bridged or are flickers.

**Scoring changes:**
- `build_all_score_computations_fn_dict` bound every lambda to the last function, so `total_distance_traveled` returned track coverage.
- `_META_bin_wise_wrapper_score_fn` dropped `a_decoder_track_length`.
- The congruent-direction ratio counted the padded first step, so it could exceed 1.

**Effects on existing outputs:**
- Raw CSV values change. In particular, `total_distance_traveled` is now the real path length, and `track_coverage_score` uses each decoder's own track length.
- To reproduce old partitions, set `SubsequencesPartitioningResult.use_legacy_partition_by_default = True`, or pass `use_legacy_partition=True` to `init_from_positions_list` / `compute_shuffle_scalar_scores`. The three scoring fixes apply in both modes.
- v1 spatial subsequences always use the legacy partition, so existing v1 CSVs still reproduce exactly.

## Not yet verified

- **v2 has only been run on the synthetic epochs above.** It has not been run on real sessions. Run the batch on a session or two and compare with `compare_algorithm_outputs` before relying on v2 counts.
- **The existing tests have not been run or updated.** `pyPhoPlaceCellAnalysis/tests/test_heuristic_sequence_partitioning.py` and `pyPhoPlaceCellAnalysis/tests/test_extract_spatial_subsequences.py` may fail where they assert the old raw-partition behaviour.
