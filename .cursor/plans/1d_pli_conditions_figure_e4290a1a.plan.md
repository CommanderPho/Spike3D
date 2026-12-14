---
name: 1D PLI conditions figure
overview: Add a standalone publication figure of curated real 1D posterior columns from the epoch86 example bundle that teach which shapes pass vs fail the position-likeness gate—restoring the old multi-column panel A idea as its own SVG/PNG under Heuristic V2 Subsequence.
todos:
  - id: add-pli-1d-plotter
    content: "Add plot_heuristic_v2_pli_1d_conditions_figure in PhoDiba2023Paper.py: 4 curated real columns, PhoPublication styling, savefig_svg_semantic"
    status: completed
  - id: write-svg
    content: Run the plotter once to write heuristic_v2_pli_1d_conditions_epoch86.svg (and optional PNG) under Figure - Heuristic V2 Subsequence
    status: completed
isProject: false
---

# 1D PLI non-position-like conditions figure

## Goal

Publication SVG (optional PNG): a row of **real** single-bin 1D posteriors that demonstrate the main ways PLI keeps or rejects a time bin. This is the multi-condition demo that used to live in schematic panel A (before panel A became the heatmap). Schematic panel A stays as-is.

## Data (fixed, real bundle bins)

Load [`SpatialSubsequencePosthocExplorer.load_epoch_example_bundle`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) from:

`E:\Dropbox (Personal)\Active\Kamran Diba Lab\Pho-Kamran-Meetings\Pho Diba Paper 2023\Figures\UneditedSources\Figure - Heuristic V2 Subsequence\example_kdiba_gor01_two_2006-6-12_16-53-46_epoch86`

Hard-pin four columns (already vetted in Dec 11 candidate plots):

| Column | Decoder / bin | Role | Label color |
|--------|---------------|------|-------------|
| 1 | `long_RL` / 7 | tight peak, score ≥ cutoff | fg — `position kept` |
| 2 | `long_LR` / 0 | flat / unstructured | red `#C62828` — `no position` |
| 3 | `short_LR` / 1 | unimodal but track-wide diffuse | red — `too diffuse` |
| 4 | `long_LR` / 6 | bimodal / two competing peaks | red — `ambiguous peaks` |

Assert each fail column has `reason == 'pli'` and `score < cutoff`; assert the kept column clears the cutoff. Scores come from `dbg['score_by_decoder']`; curves from `posterior_by_decoder[dec][:, bin]`.

## Visual language (reuse old panel A)

Mirror the former three-column draw in [`plot_heuristic_v2_subsequence_schematic`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (pre-heatmap), with PhoPublication Artboard fonts/spines:

- Vertical curves: `plot(p, x_centers)` (probability on x, position cm on y), shared y-lim from `xbin`
- Light zero-prob baseline; MAP tick + scatter on kept (fg) and fail columns that still have a finite MAP (red on fails)
- Fail curves in `drop_c` (`#979797`); kept curve in `fg` (`#231F20`)
- Corner callout: `score X.XX  ·  <phrase>` (5 pt Arial); fail phrases in `#C62828`
- Figure width **6.5 in**; one row of 4 columns; header: “Only a single tight peak counts as position-like”
- Footer: session / epoch / `PLI ≥ {cutoff}` from bundle debug
- Save via `savefig_svg_semantic`; default path:
  `.../Figure - Heuristic V2 Subsequence/heuristic_v2_pli_1d_conditions_epoch86.svg`

```mermaid
flowchart LR
  bundle[epoch86 example bundle]
  bins[Four pinned decoder bins]
  fig[Four-column 1D posterior figure]
  svg[pli_1d_conditions SVG]
  bundle --> bins --> fig --> svg
```

## Implementation

Add `plot_heuristic_v2_pli_1d_conditions_figure(...)` in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) next to `plot_heuristic_v2_subsequence_schematic` / `plot_heuristic_v2_map_step_figure`:

- Signature: `save_path=None, example_bundle_dir=None, figsize=(6.5, 2.6), write_svg=True, write_png=False`
- Nested `_subfn_*` helpers only (style ax, draw one column); no new top-level helpers
- Nested column draw reuses the same MAP line / callout conventions as the old panel A
- `save_path=None` returns fig without writing; default write goes to the UneditedSources path above
- Do **not** edit the schematic or notebooks unless asked; provide a one-cell call after implementation

## Out of scope

- Changing schematic panel A (heatmap stays)
- Synthetic posteriors (real bins only)
- Changing PLI cutoffs or scoring math
- Running tests / smoke plots unless you ask
