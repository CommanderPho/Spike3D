# Spatial subsequence extraction v2 (2026-12-10)

`SpatialSubsequenceExtraction.extract_spatial_subsequences(..., algorithm='v2')` finds position-like trajectories ("runs") in each decoder's 1D posterior for one PBE, then groups concurrent runs across decoders into joint subsequences. It responds to the failure modes F1–F17 in [2026-12-10-spatial-subsequence-extraction-evaluation.md](2026-12-10-spatial-subsequence-extraction-evaluation.md).

v2 keeps v1's eleven parameters, their meanings and their values: `same_thresh_cm=10.7`, `max_jump_distance_cm=60`, `max_ignore_bins=2`, `max_stationary_bins=4`, `min_moving_bins=3`, `max_bridge_bins=2`, PLI cutoff 0.55, `w_sharpness=0.4`, `w_locality=0.6`, sigma 0.20 and noise 0.02. Every gate v2 adds is optional and off (`None`) by default. v2 still reports the values those gates would test, per run.

v1 (`algorithm='v1'`, the default) is unchanged and gives the same output as before.

Code: `pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py`, in `SpatialSubsequenceExtraction._extract_spatial_subsequences_v2`, `_v2_runs_for_decoder` and `_v2_joint_group_runs`. The module-level helpers `detect_off_path_intrusions` and `hysteresis_monotone_legs` are shared with the raw heuristic partition (see [Raw heuristic metrics](#raw-heuristic-metrics-subsequencespartitioningresult)).

Figures: `docs/figures/2026-12-10_subsequence_v2/`. All epochs in the figures are synthetic, on a 56-bin, 37–253 cm track with 25 ms bins. To regenerate them, run these from the Spike3D folder:
- `.venv/Scripts/python.exe docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_figures.py` writes figures 1–5 (add `--print` to print the tables behind them).
- `.venv/Scripts/python.exe docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_population_benchmark.py` writes figure 6 and its summary CSV (`--n-pbe`, `--seed`).

Figures 1–3 and 5 use one-hot posteriors; figure 4 uses Gaussian posteriors so the PLI score varies; figure 6 uses a random generator described in [Population benchmark](#population-benchmark-figure-6).

Contents:
- [How v2 finds subsequences, step by step](#how-v2-finds-subsequences-step-by-step)
- [v1 vs v2 on synthetic epochs](#v1-vs-v2-on-synthetic-epochs), including [per-run metrics](#per-run-metrics-figure-4) and the [population benchmark](#population-benchmark-figure-6)
- [Output](#output)
- [Running it](#running-it)
- [Downstream analyses](#downstream-analyses)
- [Raw heuristic metrics](#raw-heuristic-metrics-subsequencespartitioningresult)
- [Not yet verified](#not-yet-verified)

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

The test uses positions only, not cell identity. Two different tracks that replay the same positions at the same time are therefore also flagged. In the population benchmark this happened in 3 of 38 two-track PBEs, where the generator had drawn nearly identical paths for the two tracks.

Redundant runs stay in the output. Downstream analyses count them unless you pass `drop_redundant_spatial_runs=True` (see [Downstream analyses](#downstream-analyses)).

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

### Per-run metrics (figure 4)

![What v2 reports for each run](figures/2026-12-10_subsequence_v2/fig4_v2_run_metrics.png)

Figure 4 shows one 12-bin trace with a 1-bin flicker, a 7.7 cm backtrack and a 3.9 cm retreat at the end. Both reversals are smaller than `same_thresh_cm`, so they stay in the leg.
- **v1** cuts the trace at the flicker. Bins 7–8 (the flicker and the bin after it) become too short, and the event is reported as two runs: 6 bins and 4 bins.
- **v2** sets the flicker aside and keeps one 11-member run with 1 intrusion.

All of v2's geometric metrics use member bins only, so the flicker never enters them:
- **Path length** (`total_distance_traveled`, 119.6 cm) includes both backtracks.
- **Span** (100.3 cm) is max − min.
- **Displacement** (96.4 cm) is |last − first|. It is smaller than the span because of the final retreat.
- **`max_step_cm`** is the largest step between consecutive members, so a flicker would not set it.

The evidence means (`mean_pli_score`, `mean_active_cells`, `mean_mass_share`) are also taken over member bins.

### Population benchmark (figure 6)

![v1 vs v2 population benchmark](figures/2026-12-10_subsequence_v2/fig6_v1_vs_v2_population_benchmark.png)

Figure 6 runs both algorithms on 400 generated PBEs with known ("planted") paths. Both use default parameters. The generator is ours, so the numbers show how each algorithm handles these particular artefacts. They are not estimates of real-data accuracy.

**Generator:**
- **PBE types:**
  - one planted path (45%);
  - the same path also on the same-track partner decoder (15%);
  - two overlapping paths on different tracks (10%);
  - a sharp posterior parked in one place, with 2.5 cm jitter (15%);
  - a sharp posterior at a random place every bin (15%).
- **Planted paths:** 5–14 bins, 8–25 cm per bin, 3 cm jitter.
- **Artefacts in each interior bin of a path:** a flicker with probability 0.08, a PLI hole with probability 0.06.

**Matching:** a planted path is recovered when one run on the same decoder, in the same direction, covers at least half of its bins. A run that overlaps no planted path (including the partner's duplicate) counts as unmatched.

| Seed 2026 | v1 | v2 | v2 + optional `min_duration_s=0.1` |
|---|---|---|---|
| Planted paths recovered | 0.88 | 0.96 | 0.95 |
| Mean fraction of path bins inside matching runs | 0.83 | 0.95 | 0.94 |
| Paths that came out as exactly one run | 0.87 | 0.97 | 0.96 |
| Best-matching run under 75% of the planted duration | 0.21 | 0.07 | 0.06 |
| Unmatched runs per 100 random-noise PBEs | 50 | 128 | 38 |
| Unmatched runs per 100 parked-posterior PBEs | 0 | 4 | 4 |
| Duplicated-path PBEs called concurrent, all decoders (ideal 0) | 0.88 | 0.98 | 0.96 |
| ... non-redundant decoders only | — | 0.00 | 0.00 |
| Two-track PBEs called concurrent, all decoders (ideal 1) | 0.84 | 0.92 | 0.92 |
| ... non-redundant decoders only | — | 0.84 | 0.84 |

The full table is `fig6_v1_vs_v2_population_benchmark_summary.csv`. Seeds 7, 11 and 99 give the same picture:

| Measure | Range over seeds 7, 11, 99 |
|---|---|
| Recovery | v1 0.89–0.90; v2 0.95–0.96 |
| Single-run paths | v1 0.88; v2 0.96–0.98 |
| Unmatched runs per 100 noise PBEs | v1 60–63; v2 119–140; v2 with the duration gate 32–50 |
| Duplicated-path PBEs called concurrent, non-redundant decoders | 0.00–0.02 |

**What it shows:**
- **v2 recovers more of each planted path, in one piece.** It loses fewer paths, covers more of their bins and splits them less. This follows from steps 3–6: flickers no longer cut runs, every piece is split at jumps, and turns are found by hysteresis.
- **`n_decoders_in_joint_nonredundant` removes the duplicated-path concurrency** that both algorithms report when all decoders are counted. Real two-track concurrency drops from 0.92 to 0.84 (0.84–1.00 across seeds); the PBEs lost are the coincident paths described in step 9.
- **v2 finds more short runs in noise (a trade-off).** On PBEs made of sharp random positions, v2 finds roughly twice as many unmatched runs as v1 (1.9–2.6× across seeds). 71% of them have exactly 3 members, the `min_moving_bins` minimum (panel f). v2 applies your three-bin minimum as stated; v1's extra rules happened to suppress many such triples.
- **v2 also keeps a few runs in parked posteriors.** Jitter now and then makes the range of a short stretch exceed `same_thresh_cm`, and v2's range test is stricter than v1's anchor test (step 5).

**The optional duration gate** `min_duration_s=0.1` (4 bins at 25 ms) cuts v2's noise runs below v1's level and costs about 1 point of recovery in this generator. Real replay can be shorter than 100 ms, so this is your call; it stays off by default. To try it:
- in the batch: `spatial_subsequences_v2_params={'min_duration_s': 0.1}`;
- on one epoch: pass `min_duration_s=0.1`.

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

**Batch (GL):** `figures_export_pbe_4decoder_pseudo2D_concat_completion_function` runs v2 on the same parent-PBE decodes as v1, when `export_spatial_subsequences=True` and `export_spatial_subsequences_v2=True` (both default to True). It writes:
- the v2 CSV `(spatial_subsequences_v2_df)_tbin-…`, next to the v1 CSV;
- `_spatial_subsequences_V2_dual_cmap.png`;
- `_spatial_subsequences_V1_vs_V2_comparison.png`, from `save_v1_v2_comparison_dual_cmap_png`;
- `_spatial_subsequence_steps_V2_epoch{i}.png` next to each v1 steps figure, for the epochs you request with `spatial_subseq_steps_epoch_idxs` / `spatial_subseq_steps_epoch_start_ts`. These use the same spike counts and pseudo2D share as the CSV.

Batch keyword arguments for v2:

| Kwarg | Default | Effect |
|---|---|---|
| `export_spatial_subsequences_v2` | True | run v2 and write its CSV and figures |
| `spatial_subsequences_v2_params` | `{}` | v2-only optional gates, e.g. `{'min_duration_s': 0.1}` |
| `context_switch_spatial_algorithm` | `'v1'` | `'v2'` gates the context-switch phenotypes and their overlay with the v2 table (falls back to v1 with a warning when no v2 table was made) |
| `drop_redundant_spatial_runs` | False | with `'v2'` above, ignore runs flagged `redundant_with` |

`callback_outputs` records `spatial_subsequences_steps_v2_paths` and `context_switch_spatial_algorithm_used`. The context-switch phenotype CSV gains a `spatial_algorithm` column.

**Across sessions:**

```python
v1_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v1')
v2_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v2')
SpatialSubsequenceExtraction.compare_algorithm_outputs(v1_df, v2_df)  # runs per PBE, joint-size fractions, median displacement / duration
```

The loader converts every v2 numeric column to numbers, and turns `redundant_with` back into `''` where the CSV round trip made it NaN.

**Post-hoc explorer** (`SpatialSubsequencePosthocExplorer`, with a v2 table):
- `enrich_spatial_df` adds `is_redundant` and `is_concurrent_nonredundant`.
- `plot_session_summaries` draws a 2×3 grid: the concurrency histogram also outlines the non-redundant count, and two extra panels show `displacement_cm` and |`linear_fit_r`|.
- `build_interactive_spatial_filter_widget` offers the v2 metrics on the y axis, colours by `is_redundant` or `is_concurrent_nonredundant`, and has a "hide v2 redundant runs" checkbox.

**Epoch browser:** `build_epoch_browser_widget` recomputes a v2 table with v2 automatically. You can also force it with `subsequence_params={'algorithm': 'v2', ...}`. The legend shows whichever v2-only reason codes occur in the epoch, and the parameter strip lists any optional gates that are on.

## Downstream analyses

The trajectory-phenotype, multi-template (sRE / dRE / tRE / qRE) and context-switch analyses in `pbe_traj_phenotypes.py` accept a v2 table wherever they accept a v1 table. The adapter `runs_from_spatial_subsequences_df` carries the v2 columns `displacement_cm`, `span_cm`, `duration_s`, `linear_fit_r`, `n_decoders_in_joint_nonredundant`, `redundant_with` and `is_redundant`.

By default, redundant runs are counted like any other run, so a v2 table gives the same concurrency as v1 for duplicated paths. To count a duplicated path once, pass `drop_redundant_spatial_runs=True` to any of:
- `classify_both_methods(spatial_df, flow_df, parent_epochs_df, drop_redundant_spatial_runs=True)`;
- `compute_multi_template_replay_both_methods(spatial_df, flow_df, ..., drop_redundant_spatial_runs=True)`;
- `ContextSwitchGrammar.compute_session(..., spatial_df=v2_df, drop_redundant_spatial_runs=True)`;
- `runs_from_spatial_subsequences_df(spatial_df, drop_redundant=True)`, the adapter itself, if you call `compute_multi_template_replay` directly.

The flag has no effect on v1 tables, which have no `redundant_with` column.

![Redundancy flag downstream](figures/2026-12-10_subsequence_v2/fig5_v2_redundancy_downstream.png)

Figure 5 shows three PBEs:
- **One decoder:** every setting gives `solo_context` / sRE.
- **long_LR and long_RL decode the same path:** this is `concurrent` / dRE under v1 and under v2 by default. With `drop_redundant_spatial_runs=True` it is `solo_context` / sRE.
- **Two tracks with different paths:** this stays `concurrent` / dRE in every setting.

The flag is off by default because it changes the dRE / qRE counts. Turn it on once you have checked the redundancy calls on real sessions, for example with the explorer's "hide v2 redundant runs" checkbox.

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

- **v2 has only been run on synthetic epochs** (figures 1–6). It has not been run on real sessions. Run the batch on a session or two and compare with `compare_algorithm_outputs` before relying on v2 counts.
- **The downstream path was checked on synthetic tables.** That check covered: CSV round trip, `load_spatial_subsequences_csvs(algorithm='v2')`, the adapter with and without `drop_redundant`, `classify_both_methods`, `compute_multi_template_replay_both_methods`, `ContextSwitchGrammar.compute_session`, and the explorer's summaries.
- **The new batch branches have not been executed.** These are the v2 steps figures and `context_switch_spatial_algorithm`. They compile and pass pyflakes, but there is no pipeline here to run the completion function.
- **The existing tests have not been run or updated.** `pyPhoPlaceCellAnalysis/tests/test_heuristic_sequence_partitioning.py` and `pyPhoPlaceCellAnalysis/tests/test_extract_spatial_subsequences.py` may fail where they assert the old raw-partition behaviour.
