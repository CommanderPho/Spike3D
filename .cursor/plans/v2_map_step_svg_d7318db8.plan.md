---
name: V2 MAP step SVG
overview: Add a publication SVG that shows heuristic-v2 processing for one decoder as stacked MAP strips in the CustomMplMultiTab visual language (position bars, Δ arrows, washes, split markers), driven by real v2 debug outputs—not SubsequencesPartitioningResult.
todos:
  - id: export-e354-bundle
    content: Export SpatialSubsequencePosthocExplorer example bundle for kdiba_gor01_one_2006-6-09_1-22-43 epoch 354 (algorithm=v2) under the Heuristic V2 Subsequence UneditedSources folder
    status: completed
  - id: add-map-step-plotter
    content: "Add plot_heuristic_v2_map_step_figure in PhoDiba2023Paper.py: five cumulative v2 MAP panels + legend, PhoPublication styling, savefig_svg_semantic"
    status: completed
  - id: write-svg
    content: Run the plotter once to write heuristic_v2_map_steps_..._e354_long_RL.svg (and optional PNG)
    status: completed
isProject: false
---

# Heuristic-v2 MAP step figure (SVG)

## Goal

Publication SVG: stacked MAP panels that walk through **real heuristic v2** for one decoder, using the same visual language as the CustomMplMultiTab diagnostic (horizontal MAP bars, bin indices, Δ arrows, pink intrusion washes, yellow jump/direction marks, kept-run triangles)—but stages and masks come from `SpatialSubsequenceExtraction` v2 debug, not `SubsequencesPartitioningResult`.

## Default example

- Session / epoch: `kdiba_gor01_one_2006-6-09_1-22-43`, `epoch_idx=354` (the post-hoc event you were viewing).
- Decoder: `long_RL` (matches the tab you exported).
- Offline data: export/load an example bundle under  
  `E:\Dropbox (Personal)\Active\Kamran Diba Lab\Pho-Kamran-Meetings\Pho Diba Paper 2023\Figures\UneditedSources\Figure - Heuristic V2 Subsequence\example_kdiba_gor01_one_2006-6-09_1-22-43_epoch354\`  
  via existing [`SpatialSubsequencePosthocExplorer.export_epoch_example_bundle`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) / `load_epoch_example_bundle` (same path as the epoch-86 schematic).

## Panel layout (one decoder, cumulative v2 stages)

Five shared-x MAP strips + right-column legend (6.5 in wide; `PhoPublicationFigureHelper` Artboard fonts/spines; `savefig_svg_semantic`):

1. **Raw MAP** — all finite `raw_map_by_decoder` bins; Δ arrows; grey bin edges.
2. **After position-likeness gate** — same MAP with PLI/evidence failures as gaps (NaN); light wash + `pli` (and `spk`/`mass` if present) labels.
3. **Flickers removed; jumps marked** — flick bins as gaps/`flick` wash; yellow dotted lines at `jump_splits_by_decoder` with Δcm labels.
4. **Stationary stretches removed** — `stat` bins as gaps/washes; remaining path continuous where kept.
5. **Retained runs** — kept members with main-sequence ▲; `intr` pink washes inside kept spans; rejected `short`/`trv` (and optional `dur`/`disp`/`fit`) marked without ▲; solid split boundaries between final runs.

Footer: session, epoch, decoder, and the live thresholds (PLI ≥ 0.55, `same_thresh_cm`, `max_jump_distance_cm`, `max_ignore_bins`, `max_stationary_bins`, `min_moving_bins`) from `dbg['params']`.

```mermaid
flowchart TD
  bundle[Epoch354 example bundle]
  dbg[v2 subsequence_debug]
  panels[Five MAP stage panels]
  svg[heuristic_v2_map_steps SVG]
  bundle --> dbg --> panels --> svg
```

## Implementation

### 1. Export the epoch-354 bundle (once)

Notebook/script call using the already-loaded post-hoc inputs (`all_sessions_spatial_subsequences_df`, `collected_outputs_directory`, `xbin`, …) → `export_epoch_example_bundle(..., session_name=..., epoch_idx=354, recompute=True, subsequence_params` with `algorithm='v2'`).

### 2. New publication function in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py)

Add `plot_heuristic_v2_map_step_figure(save_path=..., example_bundle_dir=..., decoder_name='long_RL', write_svg=True, ...)` next to [`plot_heuristic_v2_subsequence_schematic`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (~17268).

- Load bundle; require `subsequence_debug` with `raw_map_by_decoder`, `score_by_decoder`, `reason_by_decoder`, `jump_splits_by_decoder`, `runs`, `params`.
- Reconstruct each panel’s position array from **raw MAP + reason/score/jumps** (do not use `gated_map_by_decoder` alone—that already collapses flick/stat/intrusion).
- Draw each strip by calling [`SubsequencesPartitioningResult._debug_plot_time_bins_multiple`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py) with staged kwargs (reuse line/arrow/triangle/wash styles verbatim), plus v2 reason washes from [`SpatialSubsequencePosthocExplorer.BIN_REASON_COLOR_DICT`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) / `BIN_REASON_DESCRIPTIONS`.
- Legend on the right (same proxy artists as the diagnostic: MAP, bin index, edges, jumps, reason washes, kept ▲).
- Default `save_path`:  
  `.../Figure - Heuristic V2 Subsequence/heuristic_v2_map_steps_kdiba_gor01_one_2006-6-09_1-22-43_e354_long_RL.svg`

### 3. Notebook call site

Do **not** edit the archive notebook unless you ask. Provide a one-cell call that: exports the bundle if missing → calls `plot_heuristic_v2_map_step_figure` → writes the SVG.

## Out of scope

- Changing `SubsequencesPartitioningResult` or the Qt tabbed diagnostic.
- Replacing the existing concept schematic (`plot_heuristic_v2_subsequence_schematic`); this is a complementary MAP-step figure.
- Multi-decoder tabs in the SVG (single decoder; override via `decoder_name`).
