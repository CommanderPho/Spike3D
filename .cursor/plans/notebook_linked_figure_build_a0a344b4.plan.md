---
name: Notebook linked figure build
overview: After the notebook exports Figure 4 and Figure S8 panels, call LinkedFiguresPilot’s existing build in-process so only those figures are relinked into the pilot masters and written as embedded final PDFs, using the track-identity summary panels from this run.
todos:
  - id: retarget-slots
    content: Point fig4 and figS8 summary slots at the track_identity stems and ignore the other summary/legend files
    status: completed
  - id: build-api
    content: Add build(out_dir=...) and build_from_notebook(), plus CLI --out-dir
    status: completed
  - id: notebook-call
    content: Call build_from_notebook from the archive notebook export cell for enabled_figure_names and the export date
    status: completed
isProject: false
---

# Call LinkedFiguresPilot from the figure-export notebook

The notebook already writes panel SVGs into Dropbox `Inputs/2026-12-17`. [linked_figures.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\linked_figures.py) `build()` relinks those panels into the masters copied under `LinkedFiguresPilot/figures/` and writes embedded finals to `figures/_final/<date>/`. That path is only reachable from the CLI today. Add a function the notebook can call for the figures it just exported.

## Slot files for this run

Scatter stems already match the manifest. Summary slots still name the older files, which are also sitting in today’s folders. Point the summary slots at the track-identity exports:

- fig4 `F4_laps_summary` → `Figure 4_SummaryStats_track_identity_Laps_perTimeBin`
- fig4 `F4_pbes_summary` → `Figure 4_SummaryStats_track_identity_PBEs_perTimeBin`
- figS8 slot `c` → `Figure S8_SummaryStats_track_identity_all_perTimeBin`

In [figure_manifest.toml](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figure_manifest.toml), add the unused siblings (legacy unprefixed summaries, `mean_P_Short_*`, `extreme_*`, and `*_animal_legend` / `*_series_legend`) to each figure’s `ignore_files` so they are not reported as unslotted panels. Scatter slots stay as they are. S8b’s SVG is present (0 passing rows); it still fills slot `b`.

## Programmatic build

In `linked_figures.py`:

- Add optional `out_dir` to `build()`. Default stays `manifest.final_dir / <date>` (`figures/_final/<date>/` on the testing tree). When `out_dir` is set, embedded finals, `build.json`, and `index.html` go there. Masters, inputs, and reports stay inside the testing tree. An override outside that tree is allowed only for this final copy.
- Add `build_from_notebook(figure_names, *, date, out_dir=None, sync=True, rebuild_pdfs=True, previews=False, force=False)`.
  - Map notebook names to manifest keys: `Figure 4`→`fig4`, `Figure S3`→`figS3`, `Figure S4`→`figS4`, `Figure S8`→`figS8`. `Figure S9` is not in the manifest; skip it with a message.
  - Load the testing tree (pilot masters, not the Dropbox originals).
  - Sync Dropbox inputs into `figures/` first (same as the CLI), then `build()` only the mapped keys with `date=` pinned and `rebuild_pdfs=True` so today’s SVGs are rendered to panel PDFs.
  - Held keys (`figS3`, `figS4`) keep current `build()` behavior: export the master as it stands, without relinking. This run’s enabled set is only `fig4` and `figS8`, both relinked.
  - Refuse if VectorCraft’s GUI is open, unless `force=True` (existing `ensure_gui_closed`).
- Add CLI `--out-dir` so `python linked_figures.py build` can use the same override.

## Notebook call

In the export cell of [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), after `figures_out_dict = FigureS8.main_all_figs(...)`:

- Put `EXTERNAL/LinkedFiguresPilot` on `sys.path` and call `build_from_notebook(enabled_figure_names, date=active_figure_export_folder_date)`.
- Leave `out_dir` unset so candidates land in `LinkedFiguresPilot/figures/_final/<date>/`. A commented `out_dir=` shows how to redirect that copy.

```mermaid
flowchart LR
  notebook[main_all_figs] --> dropbox[Dropbox Inputs date]
  dropbox --> sync[sync into pilot figures]
  sync --> relink[relink fig4 and figS8 masters]
  relink --> finals["figures/_final/date or out_dir"]
```
