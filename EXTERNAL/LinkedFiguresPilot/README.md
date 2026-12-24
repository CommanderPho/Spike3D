# LinkedFiguresPilot

This replaces **step 2** of the paper-figure workflow: the `VectorCraft_Scripting.ipynb` cells that swapped updated panels into the master figures. Those cells needed hardcoded `figs_layer_geometry` rects, a hand-typed input date, and a live VectorCraft window.

**Step 1 does not change.** `PhoDibaPaper2024_FULL_ARCHIVE_*.ipynb` still writes panel SVGs into `Figures/UneditedSources/<Figure>/Inputs/<YYYY-MM-DD>/`. After that export, the same notebook calls `build_from_notebook` so only those figures are composed. Their Dropbox output folders are only read, apart from the panel PDFs described under [How it works](#how-it-works). The masters that get rewritten are the working copies in Dropbox `Figures/LinkedFiguresPilot/`.

On 2026-12-24 the supplemental masters moved from `UneditedSources/Figure S*/` to the top of each Figures tree, beside `Artboard 1.pdf`. Inputs, session tables, source art, and example bundles stayed nested.

Code, the manifest, tests, and this README stay in Spike3D `EXTERNAL/LinkedFiguresPilot`. Dropbox keeps only the working masters, `overlays/`, and `_final/` under `Figures/LinkedFiguresPilot/`. The live paper masters stay at the top of `Figures/`.

## How it works

- **Slots.** Every generated panel in a master is a **linked PDF**: a VectorCraft Placed Document named `slot:<name>`, linked to `<inputs>/<date>/<file>.pdf`.
  - The layout lives only in the master.
  - `figure_manifest.toml` lists which file goes in which slot, with no coordinates.
  - Figure 4 is the exception for helper arrows: `[[figure.overlay]]` stores the saved bounds of `Fig4a_ShortLongArrowAxis_y` and `Fig4b_ShortLongArrowAxis_y`, plus the SVG art exported from the hand-placed master.
  - `[[figure.label]]` stores where live text in a master sits relative to a slot (Figure 5: panel letters `a`-`d` on layer `SubfigureLetters` and the "Track Position" x-axis labels on layer `AxisLabels`). The text objects, with their font and size, live in the master; the manifest holds name, text, layer, slot, `dx`/`dy`, `anchor`, and `when_files`.
  - Figure 4 panel letters are `a`/`b`/`d` on `SubfigureLetters` and `c` on `Layer 2` beside the summary panel.
- **Updating** is a headless `links.relink` (`vectorcraft-cli`; no GUI) to the newest *usable* dated folder. A folder is usable when it is:
  - **complete:** every slot file is present;
  - **readable:** each SVG parses fully and each PDF has its header and `%%EOF`;
  - **settled:** nothing in it changed for `--settle-minutes` (default 5), so a folder the notebook is still writing is not used.

  A figure whose slots already show newer inputs is never stepped back to an older folder unless you pass `--date`.
- **Each update** relinks into a temp copy beside the master, then checks it with `verify_master` (Figure 4 also checks the helper-arrow overlays):
  - each slot is one visible, linked, current Placed Document;
  - each link lies inside the paper `Figures` folder;
  - no other link of the master is missing;
  - Figure 4 helper-arrow overlays are present, visible, and at their saved bounds.
  - Labels of the linked layout are present, visible, in place, and on the artboard; labels of other layouts are hidden.
  - Figure 4 panel letters `a`/`b`/`c`/`d` are present, visible, and at their saved bounds.

  Only then is the master backed up to `_BAK/` and swapped in. If any check fails, nothing is swapped.
- **Top-level masters.** Every master, including the supplemental figures, is a real file at the top of the tree (`Artboard 1.pdf`, `figS1_ExperimentalSetup.pdf`, …). Panel Inputs stay under `UneditedSources/<Figure>/Inputs/`.
- **SVG-only panels.** Each one is rendered to a PDF beside its SVG, by VectorCraft itself. This is the same rendering as placing the SVG. When art spills past the SVG page (e.g. a matplotlib legend), the page is fitted to the art so nothing is clipped. Matplotlib mathtext that VectorCraft would ligate (the `ff` bases on the extreme-occupancy summary titles) is split into one letter per text run on a temporary copy before that render; the notebook SVG is not edited. A panel PDF built before that prep is rendered again on the next `build`/`update`.
- **Warnings that need a look:**
  - a dated folder whose files were written on a different day than its name (the notebook's date is typed by hand);
  - a newer folder that was skipped, and why;
  - panels the notebook wrote that no slot uses;
  - slot bounds that changed (upstream page size);
  - Dropbox conflicted copies beside a master.

## Trees

`figure_manifest.toml` lists the final figures (the `## Top-level master paths:` list in `FIGURES_FINAL_PREPUB_CHECKLIST.md`, plus Figure S7) once. Their paths are relative to a **tree**:

| Tree | Root | Used when |
|---|---|---|
| `testing` (default) | Dropbox `Figures/LinkedFiguresPilot`, the working masters | always, unless `--tree deploy` |
| `deploy` | the paper's `Figures` folder | only with `--tree deploy` |

Every master and final must resolve inside the chosen tree. Panel Inputs resolve against the paper `Figures` folder. Overlay SVGs resolve against `Figures/LinkedFiguresPilot`.

## Figure states

| State | Meaning | Figures now |
|---|---|---|
| slotted | relinked by `update` / `build` | fig2, fig3, fig4, fig5, figS8 |
| `hold = "<why>"` | slots defined, but a layout or content decision is pending; `build` verifies and exports the master as is, `migrate` still writes review copies | figS2, figS3, figS4 (reasons in the manifest) |
| `static = true` | no generated panels; only verified and exported | fig1, figS1, figS6, figS7 (notes in the manifest) |

## Commands

Run from this folder with either venv:
- the bridge's: `..\VectorCraft_Scripting\.venv`, Python 3.13;
- the activated `spike3d` one: `.venv` at the repo root, Python 3.9. It reads the manifest with `tomli`, the backport of the 3.11+ `tomllib`, which it already has.

Add `--tree deploy` to act on the real `Figures` folder.

```powershell
$py = "..\VectorCraft_Scripting\.venv\Scripts\python.exe"
& $py linked_figures.py status                         # per figure: inputs folder it would use, skipped newer folders and why, warnings
& $py linked_figures.py build                          # every run after new notebook outputs: update all, verify all, export
& $py linked_figures.py verify                         # read-only check of every master as it stands
& $py linked_figures.py layers --figures fig5          # panel-like objects in a master (to write slots)
& $py linked_figures.py migrate --figures fig5         # one-time per figure: writes <master>__LINKED_REVIEW.pdf + report
& $py linked_figures.py migrate --figures fig5 --apply # one-time: rewrites the master (backed up to _BAK/)
& $py linked_figures.py update --figures fig4 --dry-run
& $py copy_dropbox_figures.py --refresh                        # refresh the working masters from the paper Figures folder
& $py -m pytest -q tests                               # offline unit tests
```

**`build`** writes these to `<tree>/_final/<YYYY-MM-DD>/`:
- each finished master under its published name; `--previews` also writes a 330 ppi PNG beside it;
- `build.json`: every relinked panel's size and sha256, so the next build can say what changed;
- `index.html`: one row per figure, with links to the before/after reports.

It exits non-zero if any figure failed, and a failed figure is never swapped. A partial build (`--figures`) updates only its own rows in the day's record.

Options:

- `--figures k1 k2`: limit the run to these figures.
- `--date YYYY-MM-DD`: pin the inputs folder. This also allows stepping back to an older folder.
- `--settle-minutes N`: default 5; `0` turns the settle check off.
- `--dry-run`: for `migrate` and `update`.
- `--rebuild-pdfs`: re-render panel PDFs from their SVGs.
- `--previews`: also write a 330 ppi PNG beside each finished PDF. Off unless you pass it.
- `--out-dir PATH`: `build` writes the embedded finals, `build.json`, and `index.html` here instead of `<tree>/_final/<today>`.
- `--force`: write while VectorCraft is running. Without it, `update`, `build` and `migrate --apply` refuse to run, because a save in the app would overwrite the update.

From the notebook, after the panel export:

```python
from linked_figures import build_from_notebook
linked_figures_build = build_from_notebook(enabled_figure_names, date=active_figure_export_folder_date, figures_config_dict=_figures_config_dict)
# linked_figures_build = build_from_notebook(..., out_dir=Path(r'E:/somewhere/finals'))
```

`build_from_notebook` refreshes the Dropbox working masters from the paper Figures folder, relinks those working masters for the mapped names (`Figure 2`→`fig2`, `Figure 3`→`fig3`, `Figure 4`→`fig4`, `Figure 5`→`fig5`, `Figure S2`→`figS2`, `Figure S3`→`figS3`, `Figure S4`→`figS4`, `Figure S7`→`figS7`, `Figure S8`→`figS8`), and writes finals to `Figures/LinkedFiguresPilot/_final/<date>/` unless `out_dir` is set. Panel Inputs are read from `Figures/UneditedSources/<Figure>/Inputs/` and are not copied. `Figure S9` has no manifest entry and is skipped. Held figures are exported as they stand. Figure S7 is static: the notebook already stacks its panels into the top-level master PDF and SVG, and `copy_dropbox_figures` refreshes those notebook-written files on each sync. Figure 2 places the notebook `Fig2a`/`Fig2b` panels and hides the restyled data/axis/title overlays; Figure 3 places `Fig3a`/`Fig3b`/`C_Data`; Figure 5 places the mosaic and legends for `export_type` (`by_session`, `by_animal`, or `across_all_animals`; default `by_animal`) at native size.

Pass the same `_figures_config_dict` used by `FigureS8.main_all_figs`. Figure 4 reads `separate_laps_pbes_figures`: `true` keeps the split Laps/PBEs 2-bar slots; `false` (the default, matching `main_all_figs`) places the combined `Figure 4_SummaryStats_all_perTimeBin` panel to the right of the scatters and widens the artboard. Hidden or otherwise unused slots, and any leftover link that still points at an old Spike3D Inputs copy, are relinked to the newest Dropbox Inputs folder that still has those panel files, so a later layout change can show them. `update` / `build` also place the printable `Fig4a_ShortLongArrowAxis_y` and `Fig4b_ShortLongArrowAxis_y` helper arrows on `Layer 2` at the bounds saved in the manifest, using the exported overlay SVGs when those named groups are missing. They also keep panel letters `a`/`b` on the scatter rows, `c` beside the summary panel, and `d` on the posterior-examples row. Figure S8 reads `overlay_filter_panels` for the S8a/S8b scatter slots and `summary_bar_primary` for slot `c` (for example `confident_long_like_share` or `diff_of_diff` uses `Figure S8_SummaryStats_all_perTimeBin`). Figure 5 reads `export_type` from `figures_config_dict` (either `figures_config_dict=_fig5_linked_figs_config` or `figures_config_dict={'Figure 5': _fig5_linked_figs_config}`): `by_animal` uses `Figure5_by_animal_soft_Pr_LongShort`, `across_all_animals` uses `Figure5_sum_across_animals_soft_Pr_LongShort`, and `by_session` uses `Figure5_by_session_soft_Pr_LongShort`. The panel letters and x-axis labels belong to the 2x2 across-all-animals mosaic, so `update` / `build` hide them for the per-animal and per-session mosaics and bring them back afterwards, moving any that drifted, recopying a deleted one from another label on its layer, and growing the artboard so the x-axis labels are not cropped. CLI `build` / `update` / `verify` take `--separate-laps-pbes-figures` or `--no-separate-laps-pbes-figures` for Figure 4; Figure S8 and Figure 5 use the notebook config when `build_from_notebook` is given `figures_config_dict`.

`copy_dropbox_figures.py` options:
- `--refresh`: replace working masters that differ from the paper masters; old copies go to `_replaced/<time>/`.
- `--dry-run`.

Without `--refresh`, existing working masters are kept, so a migrated working master survives a re-sync. Inputs are not copied.

## Moving a figure to the deploy tree

Do these one figure at a time, in the order S8, 4, 3, 2, then the held ones once each decision is made:

1. **Review in the testing tree.** Run `migrate --figures <k>`, then compare the review PDF and `reports/<time>_<k>_migrate-review/` with the original.
2. **Migrate the real master.** Run `migrate --tree deploy --figures <k> --apply`. The original goes to `_BAK/<stem>_<time>_pre-migrate.pdf` at the tree root, so copying that back undoes the step.
3. **Build.** From then on, `build --tree deploy` keeps the figure current.

To release a held figure: fix the layout or content, remove its `hold` line, then go through steps 1–3.

## Layout

- `linked_figures.py`: the pipeline and its CLI.
- `figure_manifest.toml`: the figure list.
- `copy_dropbox_figures.py`: refreshes the Dropbox working masters from the paper Figures folder.
- `tests/`: offline tests. A fake `vectorcraft-cli` covers verification and the up-to-date/kept paths.
- `reports/`: local reports (git-ignored).
- Dropbox `Figures/LinkedFiguresPilot/`: working masters, `overlays/fig4/` helper-arrow SVGs, and `_final/` outputs.
- `reports/_earlier_runs_in_real_tree/`: the first S8 trials, which ran in the deploy tree before this folder existed.
