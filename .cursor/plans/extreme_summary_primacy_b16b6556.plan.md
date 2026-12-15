---
name: Extreme summary primacy
overview: Swap Figure 4–style summary-bar primacy so extreme Short-like/Long-like occupancy is the default `fig_summary` export (keeping existing VectorCraft filenames), while session-mean P_Short remains a secondary export for every figure that already computes summary bars—including S3 multi-tbin.
todos:
  - id: config-primary
    content: Add summary_bar_primary default extreme + legacy enable_extreme mapping in main_all_figs
    status: completed
  - id: four-bar-swap
    content: "Swap four-bar primacy: extreme\to fig_summary/SummaryStats stems; mean\to fig_summary_mean_P_Short"
    status: completed
  - id: s3-multi-tbin
    content: Extend S3 multi-tbin branch to primary extreme + secondary mean exports
    status: completed
  - id: docs-notebook
    content: Update docstrings; trim notebook enable_extreme flags / note title routing
    status: completed
isProject: false
---

# Extreme occupancy as primary summary bars

## Goal
In [`FigureS8.main_all_figs`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py): **keep both** metrics, but make **extreme Short-like/Long-like** the primary summary (`fig_summary` + existing `*_SummaryStats_*` stems) for **every figure that already exports summary bars** (Figure 4, S3, S4, S8, S9). Session-mean `P_Short` becomes the secondary export.

## Current vs target

```mermaid
flowchart LR
  subgraph today [Today]
    meanRun["run session-mean P_Short"] --> figSummary["fig_summary + SummaryStats stems"]
    extremeOpt["enable_extreme=True"] --> figExtreme["fig_summary_extreme + extreme_* stems"]
  end
  subgraph target [Target]
    extremeAlways["compute_extreme_context_occupancy"] --> figSummary2["fig_summary + SummaryStats stems"]
    meanAlways["run session-mean P_Short"] --> figMean["fig_summary_mean_P_Short + mean_P_Short_* stems"]
  end
```

VectorCraft already pins primary stems like `Figure 4_SummaryStats_Laps_perTimeBin.svg` / `Figure S8_SummaryStats_PBEs_perTimeBin-PBEs.svg` — **primary extreme keeps those names** so layouts do not need renames; SVG *content* switches to the extreme metric.

## Code changes (single file)

Edit [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) inside `FigureS8.main_all_figs` (~7015–7376):

1. **Config**
   - Default primary metric to extreme for all summary-bar figures.
   - Replace opt-in `enable_extreme_occupancy_summary_bars` with always-on dual export when `should_compute_stats`.
   - Keep a small escape hatch: `summary_bar_primary='mean_P_Short'` restores old primacy (mean primary, extreme secondary with `extreme_*` stems). Default: `'extreme_occupancy'`.
   - Treat legacy `enable_extreme_occupancy_summary_bars=False` as `summary_bar_primary='mean_P_Short'` only when the new key is absent (compat for old notebooks).

2. **Four-bar path** (Figure 4 / S4 / S8 / S9 `else` branch ~7222+)
   - Factor the existing extreme compute helper (`_subfn_extreme_from_comparison_key` + overlay extreme series) so both primary and secondary can reuse it.
   - **Primary (default extreme):** call `plot_fig2_style_summary_four_bar` with extreme results; use current extreme ylabel/title/panel titles; basename kinds stay `Laps` / `PBEs` / `all` (no `extreme_` prefix); store as `fig_summary`.
   - **Secondary (mean P_Short):** existing `pre_post_delta_stats_results_dict` plot; basename kinds `mean_P_Short_Laps` / `mean_P_Short_PBEs` / `mean_P_Short_all`; store as `fig_summary_mean_P_Short`.
   - Notebook `laps_panel_title` / `pbe_panel_title` (mean-oriented) apply to the **mean** export; extreme primary keeps the extreme titles already used in the extreme block (~7351–7354).
   - Optional alias: `fig_summary_extreme = fig_summary` when primary is extreme (so older notebook lookups still work).

3. **S3 multi-tbin path** (~7202–7220)
   - Today this branch only plots mean and never runs extreme.
   - Build `results_by_tbin_extreme` by mapping each tbin’s `(laps_key, pbes_key)` through `compute_extreme_context_occupancy(comparison._data)` (same helper as four-bar; plot API already accepts dicts with `session_summary` + `mean_pre`/`mean_post` aliases).
   - Primary: `plot_fig2_style_summary_multi_tbin_bars(..., results_by_tbin_extreme, ylabel/title for extreme, same `*_by_time_bin_size` basename)`.
   - Secondary: current mean `results_by_tbin` with basename `..._by_time_bin_size_mean_P_Short` → `fig_summary_mean_P_Short`.

4. **Defaults / docs**
   - Built-in `figures_config_dict` defaults: drop redundant `enable_extreme_occupancy_summary_bars: True` (behavior is default); document `summary_bar_primary`.
   - Update docstrings on `compute_extreme_context_occupancy` and `main_all_figs` that still call extreme an “alternative, not a replacement.”

## Notebook

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) export cell (~lines 1–123):
- Remove `enable_extreme_occupancy_summary_bars: True` from Figure 4 / S8 (optional; harmless if left as legacy True).
- Keep mean-oriented panel titles; they will attach to the secondary mean export after the code change.
- Standalone extreme exploratory cell becomes redundant for export (can leave as a quick check).

## Out of scope
- No VectorCraft layout path renames (primary stems unchanged).
- No tests/smoke runs unless you ask later.
