---
name: "Publication notebook extract"
overview: "Rebuild PhoDibaPaper2024.ipynb from the archive as an execution-ordered publication notebook. The archive stays unchanged. Each copied code cell keeps its source and gets the tags required for its figure to run."
todos:
  - id: "copy-spine"
    content: "Replace PhoDibaPaper2024.ipynb with the archive cells listed above, in that execution order, plus section markdown. Do not modify the archive."
    status: in_progress
  - id: "tag-cells"
    content: "Apply run_main, run_for_publication, and section tags so each figure tag includes the shared cells it reads."
    status: pending
isProject: false
---

# Publication notebook extract

Leave [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) untouched. Replace the 11-cell stub [PhoDibaPaper2024.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024.ipynb) with copies of the result cells below, in this order. Copy source and existing comments verbatim. Strip outputs (the archive cells already have none). Do not execute the notebook.

Add a short markdown header before each section. The header names the section, the run tag, and the archive cell indexes it came from. Do not copy exploratory markdown, image dumps, prints, empty cells, validation blocks, or later duplicate recomputes (the second shuffle-predicate cell 715, bootstrap cells 639–710, Fig2 debug 341–387, and the 2026-10-14 LdC experiments 406–417).

## Tag rules

Every code cell gets tags so a Jupyter tag filter is runnable:

- Shared prefix cells (setup, cutoff, CSV load, publication folders) get `run_main` and `run_for_publication`, plus every `run-fig-*` tag for a section that needs them.
- Section-only cells get `run_for_publication` and that section’s tag. If a later section reads their variables, add that later tag too.
- Keep useful existing tags that still apply (`run_fat`, `remove-input`, `figure-4`, `figure-5`, `figure-s2`, `figure-s7`, `figure-s8`). Drop `remove-cell` so the copied cell is part of the notebook. Drop `skip`.
- No untagged code cells.

Section tags: `run-fig-1`, `run-fig-2`, `run-fig-3`, `run-fig-4`, `run-fig-5`, `run-fig-s2`, `run-fig-s7`, `run-fig-s8`.

## Execution order and archive cells

Shared prefix, needed by every figure:

- 0 setup and imports (`remove-input`)
- 1 collected-outputs paths
- 3 matplotlib imports
- 4 plotly imports
- 6 `cuttoff_date = datetime(2026, 12, 18)`
- 8 `load_across_sessions_exported_files` (also `run-fig-4`, `run-fig-5` because later cells read the unpacked frames and `ripple_EpochScoreShuffle_df`)
- 301 publication `mpl` style, neuron-stats CSV, and `fig*_export_folder` paths. This cell sets `additional_filter_predicates = {}`, so it stays before the Fig4 predicate cell.

Figure 1 (`run-fig-1`):

- 321 import of `CellFieldRemappingModels` (only the import is required; keep the cell)
- 324 `fix_has_considerable_remapping_column`
- 325 track outlines
- 326–329 remapping diagram
- Session table waits until `df_filter` exists (after the Fig4 filter cell below): cell 333

Figure 4 data used by the session table, Fig4, and Fig5 (`run-fig-4`, and `run-fig-5` on the filter/predicate cells):

- 125 `_perform_update_df_context_metadata`
- 233 `FAT_df = None`, then 234 FAT init, then 246 epoch/time-bin split (`run_fat`)
- 150 `DataFrameFilter` build
- 434 shuffle-significance predicates (mutates `additional_filter_predicates` / `df_filter`)
- 333 Fig1 session inventory table (`run-fig-1` only; it reads `df_filter`)

Figure 2 (`run-fig-2`), using `active_set_membership_from_user_annotations` from cell 339:

- 336 load inst-FR pickle for `2026-11-26`
- 339 user-annotation exclusivity column
- 419 PBE axis names consumed by the bar call
- 392 bar graphs
- 393 copy SVGs into `fig2_export_folder_temp`

Figure 3 (`run-fig-3`):

- 420 copy inst-FR frame to `long_short_fr_indicies_analysis_table` (also tag 336 `run-fig-3`)
- 422 FRI scatter, binomial test, and SVG export

Figure 4 results (`run-fig-4`), after the filter cell:

- 437 extreme occupancy bars
- 439 laps vs PBEs `P_opposite`
- 441 `P_opposite` difference-of-differences
- 443 laps vs PBEs two-way ANOVA
- 446 track-identity transition
- 448 pre Long-like vs post Short-like
- 461 interactive `DataFrameFilter` scatter. It already skips hover when `all_sessions_exported_posteriors_raw_dict` is missing, so the H5 load cells 63–64 stay in the archive.
- 478 spatial-subsequence mask (`run-fig-s8` and `run-fig-5` as well; Fig5 treats that mask as optional)
- 479 `FigureS8.main_all_figs` non-interactive export (`run-fig-s8`)
- 678 `df_filter.export_for_publication` (needs `export_suffix` from 461)

Figure 5 (`run-fig-5`):

- 544 Fig5 CSV selection at `time_bin_size = 0.075`
- 546 track bounds
- 547 `Figure5` import
- 548 `Figure5.export_decoded_occupancy_mosaics`

Figure S7 (`run-fig-s7`):

- 760 example bundle dir
- 761 map-step figure
- 762 PLI conditions figure
- 763 vertical stack of the S7 SVGs

Figure S2 (`run-fig-s2`):

- 765 load the one decoded-posteriors HDF5
- 766 `plot_map_based_context_decoder_walkthru`

## What will not change

- No edits inside copied analysis code, dates, or thresholds. Ordering is what makes `additional_filter_predicates` survive.
- No notebook execution and no tests.
- Archive cell numbers stay only in the new section markdown, as provenance.