---
name: Context-switch grammar phenotypes
overview: Add a per-session, threshold-fitted run-length grammar over the 4-context marginal (track level, then direction level) to `pbe_traj_phenotypes.py`. Gate it with the spatial_pli and flow trajectory runs, export per-PBE and per-run CSVs from the PBE concat batch completion, and render a per-session full-timeline overlay figure based on the dual-cmap export so the labels can be checked visually.
todos:
  - id: grammar-core
    content: "Add ContextSwitchGrammar to pbe_traj_phenotypes.py: fit_session_thresholds (Otsu per level + fallback), label_runs, match_grammar, classify_epoch (two-level)"
    status: completed
  - id: traj-gating
    content: Add gate_with_traj_runs + compute_session (phenotypes_df, runs_df, thresholds, 2x2 agreement + Cohen kappa per method)
    status: completed
  - id: fig-hooks
    content: Add opt-in extra_row_ratios / extra_rows_draw_fn to _make_vertical_export_figure and save_full_timeline_dual_cmap_png
    status: completed
  - id: overlay-png
    content: Implement ContextSwitchGrammar.save_overlay_png with track-share, direction-share, and phenotype strip rows + ConstA/crossfade/ConstB brackets on context row
    status: completed
  - id: batch-wire
    content: Wire compute + two CSV exports + overlay PNG into figures_export_pbe_4decoder_pseudo2D_concat_completion_function behind export_context_switch_phenotypes
    status: completed
isProject: false
---

# Context-switch grammar phenotypes (solo / multiplex / edge-dwell)

## Where the data already is

The batch function `figures_export_pbe_4decoder_pseudo2D_concat_completion_function` in [batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) already holds every input this analysis needs, all indexed by the same parent-PBE `epoch_idx`:

- `per_event_context_marginals`: a list of `(4, n_t)` arrays, one per parent PBE, built at about line 7469.
- `spatial_subsequences_df` and `posterior_flow_trajectories_df`: the per-decoder `start_bin`/`end_bin` runs, built at about lines 7236 and 7256.
- `spatial_parent_epochs_ref` (start and stop times), `decoder_names`, `t_delta`, and the decoder results used by the dual-cmap figure.

```mermaid
flowchart TD
    ctxMarg["per_event_context_marginals (4,T) per PBE"] --> fitThr[fit_session_thresholds]
    fitThr --> labelRuns["label_runs: track level, then direction level"]
    labelRuns --> grammar[match_grammar]
    spatialDf[spatial_subsequences_df] --> gate["traj gating + 1D concurrency"]
    flowDf[posterior_flow_trajectories_df] --> gate
    grammar --> gate
    gate --> phenoCsv["(context_switch_phenotypes_df) CSV"]
    labelRuns --> runsCsv["(context_switch_runs_df) CSV"]
    gate --> overlayPng["_context_switch_overlay.png"]
```

## 1. New `ContextSwitchGrammar` class in [pbe_traj_phenotypes.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\pbe_traj_phenotypes.py)

All new methods are `@classmethod`s on one class, so no new top-level helpers are added. Single-use helpers become nested `_subfn_*` functions.

- **Context mapping:** marginal rows follow `decoder_names` order. Track per row comes from the existing `track_context_from_decoder_name`, and direction comes from the `LR`/`RL` suffix. The order has to be checked against the pseudo2D decoder's context order once at implementation time, because the export labels in `_draw_pseudo2d_context_export_rows` list `Long◀` first.
- `**fit_session_thresholds(per_event_context_marginals, decoder_names, ...) -> dict**` (the per-session fit):
  - Pool every finite bin in the session.
  - Track level: r=S_t, and confidence u=|2r-1|.
  - Direction level: r=d_t on bins where the track share is at least the fitted track threshold; Long and Short are pooled together.
  - For each level, find the Otsu split u^ *on the histogram of u. Set \theta_{hi}=(1+u^*)/2, clipped to [0.6, 0.9], and \theta_{lo}=\max(0.55, \theta_{hi}-0.1).
  - Fall back to 0.75 / 0.65 when there are fewer than about 200 bins or the histogram has a single mode, and set `fit_fallback=True`.
  - Return `th_hi`, `th_lo`, `n_bins` and `fit_fallback` for each level.
- `**label_runs(r, th_hi, th_lo, k_min=3) -> pd.DataFrame`:**
  - Label each bin A, B or X with hysteresis; NaN bins become X.
  - Collapse into runs, then absorb A or B runs shorter than `k_min` into neighbouring X runs.
  - Per-run columns: `symbol, start_bin, end_bin, n_bins, mean_r, delta_r, kendall_tau, frac_nan`.
- `**match_grammar(runs, k_min=3, w_max=4, k_edge=3, tau_mono=0.6, delta_r_min=0.5, edge_band=(0.25, 0.75), slope_flat=...) -> dict`:** returns one of `solo | multiplex_switch | multiplex_crossfade | multi_switch | flicker | edge_dwell | non_replay`, plus:
  - `n_switches`, `crossfade_width_bins` (10–90% width), `crossfade_t0_bin`;
  - `constA_bins` and `constB_bins` as start/end bins, with the A and B symbols;
  - `edge_dwell_bins`;
  - `is_eligible_multiplex`, which is true when the event has at least `2*k_min` bins.
- `**classify_epoch(ctx_4xT, thresholds, decoder_names, ...) -> (row, runs_df)`:**
  - Two levels: run the track grammar first, then run the direction grammar inside each committed Long or Short run.
  - Build a composite label such as `multiplex_crossfade:long_LR->short_RL`, `solo:long (dir switch LR->RL)`.
  - The edge-dwell check additionally requires the pair mass to be at least 0.8.
- `**gate_with_traj_runs(row, epoch_runs_qualified, method) -> row`:** uses the output of `qualify_traj_runs` on `runs_from_spatial_subsequences_df` / `runs_from_flow_trajectories_df`. Adds these columns, prefixed with the method name:
  - `{method}_trajA_frac` and `{method}_trajB_frac`: the fraction of ConstA / ConstB covered by trajectory runs on the matching track;
  - `{method}_traj_gate_pass`;
  - `{method}_traj_in_crossfade` (none / A / B / both);
  - `{method}_1d_concurrent`, reusing `_subfn_has_multi_decoder_overlap`.
- `**compute_session(per_event_context_marginals, parent_epochs_df, decoder_names, spatial_df=None, flow_df=None, **grammar_kwargs) -> dict`:**
  - Returns `phenotypes_df` (one row per PBE), `runs_df` (one row per run, with `level` set to `track`, `dir_long` or `dir_short`), the `thresholds` dict, and an `agreement` dict.
  - `agreement` holds, per method, the 2×2 counts of marginal edge dwell against 1D overlap, plus Cohen's κ.
  - The fitted thresholds are repeated as columns on `phenotypes_df`.
  - `phenotypes_df` carries `parent_epoch_start`, so `merge_pbe_traj_phenotypes_onto_fat_df(..., {'ctxswitch': phenotypes_df})` works without changes.
  - If `n_t` differs between the marginal and the 1D decodes, truncate to the minimum and set `bin_count_mismatch=True`.
- `**save_overlay_png(...)`:** see section 3.

## 2. Batch wiring in [batch_user_completion_helpers.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py)

- Add a kwarg `export_context_switch_phenotypes: bool = True` to the completion signature, keeping the signature on a single line.
- Right after the `per_event_context_marginals` loop ends (about line 7505) and before the interactive early return, add its own `try` block that:
  - calls `ContextSwitchGrammar.compute_session(...)`;
  - writes `(context_switch_phenotypes_df)_tbin-{tbin}` and `(context_switch_runs_df)_tbin-{tbin}` via `curr_active_pipeline.build_complete_session_identifier_filename_string`, the same way as the spatial/flow CSVs;
  - stores `context_switch_phenotypes_csv_path`, `context_switch_runs_csv_path`, `context_switch_thresholds` and `context_switch_agreement` in `callback_outputs`;
  - prints the fitted thresholds, the phenotype counts and κ.
- After the flow dual-cmap block (about line 7815), add another `try` block that calls `ContextSwitchGrammar.save_overlay_png(...)` to write `{combined_image_basename}_context_switch_overlay.png` and store `context_switch_overlay_path`.

## 3. Validation figure (built on the dual-cmap export)

Minimal, opt-in extensions in [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py). Existing callers are unaffected:

- `_make_vertical_export_figure(..., extra_row_ratios: Optional[List[float]] = None)` appends spacer and content slots under the context row.
- `save_full_timeline_dual_cmap_png(..., extra_row_ratios=None, extra_rows_draw_fn: Optional[Callable] = None)` calls `extra_rows_draw_fn(extra_axes, ax_marg, col0, col1, included_epoch_idxs, included_epoch_col0, included_epoch_col1, is_first_chunk, is_last_chunk)` for each chunk, before the epoch under-labels. The under-labels move to the last of the extra axes.

`ContextSwitchGrammar.save_overlay_png` calls this with `spatial_df` set to the qualified spatial_pli runs and `per_decoder_member_mask=True`, so Blues marks each decoder's own trajectory runs. Its nested `_subfn_draw_extra_rows` draws three extra rows:

1. **Track share S_t:** a step line on [0, 1], dashed lines at the fitted \theta_{hi}, \theta_{lo} and their mirrors, and translucent background spans per run. Long, Short and mixed get distinct non-Blues/Reds colours; crossfade X runs are hatched and edge-dwell runs get their own colour.
2. **Direction share d_t:** the same style, drawn only on committed track runs and NaN elsewhere.
3. **Phenotype strip:** a short code per PBE, centred on its column (`SOLO L`, `MUX L>S xf3`, `MULTI`, `FLK`, `EDGE`, `NR`). The box colour is set by phenotype. Next to it go the spatial_pli and flow trajectory-gate pass marks and a concurrency-agreement code (`M`, `1D`, `M+1D`).

In addition, ConstA, crossfade and ConstB brackets are drawn as thin outlines on `ax_marg`, so they line up with the existing grey 4-context row.

## Notes

- Before editing any file, call `precheck_file` on it, as the project's projectmem rules require. After implementing, record the design with `add_decision`.
- Every `for` loop gets an `## END for ...` comment. Function signatures stay on one line. Unused imports are left in place.
- No tests or smoke runs unless you ask for them.