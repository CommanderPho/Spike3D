---
name: Fig4 extreme occupancy bars
overview: Add a Figure 4 alternative summary-bar path that tests pre-delta Short-like (P_Short > 0.9) vs post-delta Long-like (P_Short < 0.1) session fractions, reuse the existing four-bar plotter, and document the API plus a notebook call site.
todos:
  - id: add-extreme-occupancy-helper
    content: Add compute_extreme_context_occupancy after compute_mode_ratio with session fractions, aliases, sign-flip p, Usage docstring
    status: completed
  - id: notebook-wire-document
    content: Replace Fig4 stub cell with documented call + remapped extreme summary bars; leave mean-P_Short bars unchanged
    status: completed
isProject: false
---

# Fig4 extreme Short/Long-like occupancy bars

## Definition (locked)
- **Short-like**: `P_Short > 0.9`; **Long-like**: `P_Short < 0.1` (both pre-Δ and post-Δ).
- Per session: `frac_short_like_pre`, `frac_long_like_pre`, `frac_short_like_post`, `frac_long_like_post` (counts / period bin count).
- **Headline contrast**: `delta = frac_long_like_post - frac_short_like_pre`; session-level paired sign-flip p-value (same spirit as `run()` session tests).
- **Bar panel**: remapped Figure-4-shaped four bars (Laps pre/post, PBEs pre/post) with aliased `mean_pre=frac_short_like_pre`, `mean_post=frac_long_like_post` so `plot_fig2_style_summary_four_bar` needs no new kwargs. Primary mean-`P_Short` bars stay unchanged.

## Code ([PhoDiba2023Paper.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) `PrePostDeltaDistributionComparison`)

1. Add `@classmethod compute_extreme_context_occupancy(...)` immediately after `compute_mode_ratio` (~4047).
   - Inputs: time-bin `df`, `value_col='P_Short'`, `condition_col`, `animal_col`, `session_col`, `pre_label`/`post_label`, `low_threshold=0.1`, `high_threshold=0.9`, `n_permutations=2000`, `random_state`.
   - Per `(animal, session)`: count Short/Long-like in pre and post; store fractions + counts; skip sessions missing either period.
   - Alias for the bar plotter: `mean_pre = frac_short_like_pre`, `mean_post = frac_long_like_post`, `mean_difference_post_minus_pre = mean_post - mean_pre`.
   - p-value: nested `_subfn_paired_sign_flip` reusing the same two-sided sign-flip logic as `_paired_sign_permutation_test` (no full class instance required).
   - Return a run-like `dict`: `session_summary`, `p_value`, `p_value_effect='delta_post_long_minus_pre_short'`, thresholds, `n_sessions`, plus a short status string that this is extreme-bin occupancy (not mean `P_Short`).

2. Docstring **Usage** block documenting the definition, the remapped bar call, and that this is an alternative to the mean-`P_Short` summary (not a replacement).

3. Do **not** change `compute_mode_ratio` defaults (0.25/0.75) or the primary `plot_fig2_style_summary_four_bar` path inside `FigureS8.main`.

```mermaid
flowchart TD
  tbinDf[Laps_or_PBE_time_bin_df]
  occ[compute_extreme_context_occupancy]
  summary[session_summary with mean_pre alias]
  bars[plot_fig2_style_summary_four_bar]
  tbinDf --> occ --> summary --> bars
```

## Notebook ([PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb))

1. Replace the empty stub cell (the two-line comment at Figure 4) with a short markdown note + code that:
   - Calls `compute_extreme_context_occupancy` on the same filtered Laps/PBEs time-bin dfs used for Fig4 stats.
   - Plots via `plot_fig2_style_summary_four_bar(laps_extreme, pbe_extreme, ylabel=..., fig_file_name='figure4_summary_extreme_short_long_bars')`.
   - States that primary mean-`P_Short` bars remain the main Figure 4 summary.

2. Keep the existing mean-`P_Short` summary cell (`plot_fig2_style_summary_four_bar` on `_perTimeBin_Laps` / `_perTimeBin_PBEs`) untouched.

## Docs
- Primary documentation: classmethod docstring (definition, thresholds, contrast, Usage, caveat that mid-bin mass is ignored).
- Brief note in the notebook cell pointing at the helper (no new standalone markdown file).

## Out of scope
- Changing Figure 4 / S8 / S9 publication default exports or `FigureS8.main_all_figs`.
- Softening thresholds via `compute_mode_ratio`.
- Tests/smoke runs unless requested.
