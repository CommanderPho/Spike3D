---
name: Fig4 confident share bars
overview: Add `summary_bar_primary='confident_long_like_share'` so `main_all_figs` can export the 2026-12-23 stacked Long-like/Short-like share bars, including Figure 4’s split Laps/PBEs 2-bar figures, and switch the archive notebook Figure 4 config to that primary.
todos:
  - id: extend-plot-fn
    content: Extend plot_confident_long_like_share for separate Laps/PBEs 2-bar stacked figures, publication fonts, save/export, and dict return
    status: completed
  - id: wire-main-all-figs
    content: Add summary_bar_primary='confident_long_like_share' to consume_summary_bar_figure_config and main_all_figs, using Figure 4 constrained frames and existing SummaryStats_Laps/PBEs stems
    status: completed
  - id: update-archive-notebook
    content: Switch archive notebook Figure 4 config to confident_long_like_share and keep separate_laps_pbes_figures=True
    status: completed
isProject: false
---

# Figure 4 confident long-like share bars

## Goal

Wire [`PrePostDeltaDistributionComparison.plot_confident_long_like_share`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) into [`FigureS8.main_all_figs`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) as a new primary summary metric, and make that plot support Figure 4’s `'separate_laps_pbes_figures': True` split.

Confirmed choices:
- New `summary_bar_primary='confident_long_like_share'`
- Switch the attached archive notebook Figure 4 config off `mean_P_same`
- Split figures keep the stacked Long-like/Short-like 100% bars (Laps pre/post; PBEs pre/post)
- Font sizes follow the existing publication summary-bar convention

## Current gap

The exploratory cell computes/plots the 4-bar share panel, but `main_all_figs` only knows `extreme_occupancy`, `mean_P_Short`, `mean_P_opposite`, `mean_P_same`, and `track_identity`. `plot_confident_long_like_share` currently:
- draws one combined 4-bar panel only
- hardcodes 8–9 pt fonts and `(3.5, 3.55)` figsize
- returns `(fig, ax)` and does not save/export

Figure 4 VectorCraft slots already expect:
- `Figure 4_SummaryStats_Laps_perTimeBin.svg`
- `Figure 4_SummaryStats_PBEs_perTimeBin.svg`

## Plot function changes

Update `plot_confident_long_like_share` in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py):

- Keep the combined 4-bar panel as the default (`separate_laps_pbes_figures=False`).
- Add `separate_laps_pbes_figures=True`: two figures, each with two stacked bars (`pre-Δ` / `post-Δ`).
  - Laps panel: `laps_pre_minus_post` bracket only
  - PBEs panel: `pbe_pre_minus_post` bracket only
  - Drop the cross-panel `post_pbe_minus_laps` bracket on the split figures (it needs both groups on one axes)
- Add export kwargs used by `main_all_figs`: `save_figure`, `export_folder`, `fig_file_name`, `laps_fig_file_name`, `pbe_fig_file_name`, `fignum`, `figsize`, `export_legend_separately`, `prepare_for_publication`
- Return a dict compatible with existing summary storage: `fig`, `ax`, `figs`, `laps`, `pbe`, `saved_paths`
- Keep the exploratory notebook call working: if the caller still unpacks `_fig, _ax = ...`, either keep a tuple-compatible return for the default interactive path, or update that cell (notebook is in context)

Publication styling, matching `plot_fig2_style_summary_four_bar`:
- `PhoPublicationFigureHelper.get_figure2_bar_style(...)` then `align_to_publication_text_sizes(...)`
- ticks / axis labels / group labels: `text_sizes_pts['axes']` (6.75 pt)
- titles: `text_sizes_pts['titles']` (9 pt)
- legends / p-value labels: `text_sizes_pts['insets']` (6.75 pt)
- Arial, existing animal markers (`gor01`=`o`, `vvp01`=`^`, `pin01`=`s`) and publication names (`rat1`/`rat3`/`rat2`)
- Figure 4 split panels use `FigureS8.summary_bar_figsize_for_fig_name('Figure 4')` → reduced width `(1.35, 2.18)`; keep width 1.35 in so VectorCraft slots still fit, and only grow height if the stacked bars plus one bracket cannot fit

Reuse the existing four-bar save path (`build_and_write_to_file` + SVG + optional standalone legend SVGs) rather than inventing a new exporter.

## `main_all_figs` wiring

In [`consume_summary_bar_figure_config`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) and `main_all_figs`:

- Accept `'confident_long_like_share'` as a `summary_bar_primary` value
- Capture Figure 4 constrained `_perTimeBin` frames the same way track-identity already does (`_captured_base_frames` + `_final_per_time_bin_track_identity_frames`), so Laps/PBEs use `is_track_body` / `is_long_duration` rather than the exploratory cell’s less-filtered `df_filter` frames
- Call `compute_confident_long_like_share(laps_df, pbe_df)` on those frames
- When this metric is primary:
  - plot with `plot_confident_long_like_share(..., separate_laps_pbes_figures=fig_separate_laps_pbes_figures)`
  - primary stems stay `Figure 4_SummaryStats_Laps_perTimeBin` / `..._PBEs_...` (no extra prefix), so LinkedFigures/VectorCraft keep working
  - store `fig_summary` and alias `fig_summary_confident_long_like_share`
  - keep the usual secondary exports: extreme occupancy and session-mean `P_Short`
- Optional config dict: `confident_long_like_share_kwargs` / `confident_long_like_share_plot_kwargs` for thresholds and plot overrides
- Overlay series: Figure 4 currently has overlays off. This metric is a joint Laps+PBEs share; if overlay predicates are present, plot the base population and skip overlay bar series for this metric
- S3 multi-tbin: `compute_confident_long_like_share` requires one `time_bin_size`. If this primary is selected on S3, compute/plot per time-bin group rather than pooling; if that path is not needed for this Figure 4 request, warn and leave S3 on its current multi-tbin exporter unless the primary is actually set

S8 is PBEs-only for scatters, but the share metric still needs Laps as the control; capture already keeps Laps frames even when scatters skip them.

## Notebook

Update only the attached archive notebook [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb):

- Figure 4 config: `'summary_bar_primary': 'confident_long_like_share'`
- keep `'separate_laps_pbes_figures': True`
- update the comment that currently describes `mean_P_same`
- if the plot return type changes, update the exploratory 2026-12-23 cell that currently unpacks `_fig, _ax`

[`PhoDibaPaper2024.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024.ipynb) has the same Figure 4 `mean_P_same` config but is not in this conversation’s context; leave it unless you want that notebook updated too.

## Out of scope

- No tests or smoke runs unless you ask
- Do not change default primacy for figures that omit `summary_bar_primary` (still `extreme_occupancy`)
- Do not replace `mean_P_same` as an available option; Figure 4 just stops selecting it