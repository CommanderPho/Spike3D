---
name: figS8 four-panel slots
overview: Point figS8’s manifest at the four panels that are actually on the new master (S8a, S8b, S8c, and the bottom-right summary), then remigrate the testing master so `build` can relink them.
todos:
  - id: update-manifest
    content: Add figS8 slot S8c and ignore the separate legend and mean_P_Short exports in figure_manifest.toml
    status: completed
  - id: migrate-review
    content: Migrate the testing figS8 master to a review PDF and check the four on-artboard panels
    status: completed
  - id: apply-build
    content: Apply the migration and build --figure figS8 against Inputs/2026-12-16
    status: completed
isProject: false
---

# Update figS8 for the four-panel master

The testing master at [`figures/UneditedSources/Figure S8 - Effect of Heuristic-filtering P_Short Scatter over Time - perTimeBin/figS8_EffectHeuristicFiltering_perTimeBin.pdf`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figures\UneditedSources\Figure S8 - Effect of Heuristic-filtering P_Short Scatter over Time - perTimeBin\figS8_EffectHeuristicFiltering_perTimeBin.pdf) is the unmigrated Dropbox original (10 Dec). It has no `slot:` objects, which is why `build` now stops with `run migrate first`.

`layers` shows the printed layout is a 2×2, not the three slots in [`figure_manifest.toml`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figure_manifest.toml):

- `ScatterOverTime_PBEs_perTimeBin_S8a.svg` — top left, visible
- `ScatterOverTime_PBEs_perTimeBin_S8b.svg` — bottom left, visible
- `ScatterOverTime_PBEs_perTimeBin_S8c.svg` — top right, visible (currently in `ignore_files`)
- `Figure S8_SummaryStats_PBEs_perTimeBin-PBEs.svg` — bottom right, visible at (483, 186)

The last successful update (06:22) was still driving `S8_summary` from the hidden pasteboard copy at y≈377, so the printed summary never moved. Today’s `2026-12-16` inputs already contain `S8a`/`S8b`/`S8c` plus `Figure S8_SummaryStats_PBEs_perTimeBin-PBEs.svg`.

Legends are no longer drawn on the summary (`export_legend_separately=True` in `FigureS8.SUMMARY_BAR_STYLE`). The master has no legend objects, so those files stay unplaced. Same for the secondary `mean_P_Short_*` exports. There is no `S8d` file in `2026-12-16`.

```mermaid
flowchart TB
  subgraph leftCol [left column]
    S8a[S8a scatter]
    S8b[S8b scatter]
  end
  subgraph rightCol [right column]
    S8c[S8c scatter]
    summary[summary bars]
  end
```

## Manifest

In the `figS8` block of [`figure_manifest.toml`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figure_manifest.toml):

- Add a slot `S8c` → `ScatterOverTime_PBEs_perTimeBin_S8c`, `legacy_name = "ScatterOverTime_PBEs_perTimeBin_S8c.svg"`.
- Keep `S8a`, `S8b`, and `S8_summary` (same legacy names; migrate already picks the one visible object on the artboard).
- Replace `ignore_files` so `S8c` is no longer ignored, and list the notebook files this layout does not place:
  - `Figure S8_SummaryStats_PBEs_perTimeBin-PBEs_animal_legend`
  - `Figure S8_SummaryStats_PBEs_perTimeBin-PBEs_series_legend`
  - `Figure S8_SummaryStats_mean_P_Short_PBEs_perTimeBin-PBEs`
  - `Figure S8_SummaryStats_mean_P_Short_PBEs_perTimeBin-PBEs_animal_legend`
  - `Figure S8_SummaryStats_mean_P_Short_PBEs_perTimeBin-PBEs_series_legend`
- Leave `purge_hidden_containing = [".svg"]`. That still deletes hidden copies, including the hidden `_5SERIES` group, which does not print.

The new summary SVG is 276.7×212.3 pt (legends stripped). The embedded bottom-right group is 320.9×165.9 pt, so migrate will scale and warn. The review PDF is the check.

No change to [`linked_figures.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\linked_figures.py). The `placementOptions` failure on object 20312 was the previous migrated master (that id was `slot:S8a`); it was then replaced by this unmigrated file.

## Remigrate the testing copy only

From `EXTERNAL/LinkedFiguresPilot`, with the repo venv:

1. `linked_figures.py migrate --figures figS8` — writes `figS8_EffectHeuristicFiltering_perTimeBin__LINKED_REVIEW.pdf` plus a before/after report. Does not touch the deploy tree.
2. If that review shows S8a/S8b/S8c/summary in the four cells, `migrate --figures figS8 --apply` (backup goes to `_BAK/`).
3. `linked_figures.py build --figure figS8` so the testing master relinks to `Inputs/2026-12-16` and exports under `figures/_final/2026-12-16/`.
