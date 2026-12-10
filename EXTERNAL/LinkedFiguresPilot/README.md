# LinkedFiguresPilot

A pilot replacement for **step 2** of the paper-figure workflow: the `VectorCraft_Scripting.ipynb` cells that swap updated panels into the master figures (hardcoded `figs_layer_geometry` rects + `replace_layers` in a live VectorCraft window).

Step 1 does not change: `PhoDibaPaper2024_FULL_ARCHIVE_*.ipynb` still writes panel SVGs into `UneditedSources/<Figure>/Inputs/<YYYY-MM-DD>/`.

**Isolation:** everything here runs only on copies in `./figures`, made by `sync_figures.py`. Every path in `figure_manifest.toml` must resolve inside its `sandbox` (`figures/`), so a typo cannot reach the real Figures tree. `sync_figures.py` only reads the real tree. Nothing in `../VectorCraft_Scripting` is modified: its `src/` is imported as is.

## How it works

- Every panel in a master is a **linked PDF**: a VectorCraft Placed Document named `slot:<name>`, linked to `<inputs>/<date>/<file>.pdf`.
- The layout lives only in the master. The manifest lists which file goes in which slot, with no coordinates.
- **Updating** is a headless `links.relink` to the newest *complete* dated folder. The result is then checked, the master backed up to `_BAK/` and swapped, and a before/after report written.
- **SVG-only panels:** each is rendered once to a PDF beside its SVG by VectorCraft itself, which is the same rendering as placing the SVG. When art spills past the SVG page (for example a matplotlib legend), the page is fitted to the art so nothing is clipped.

## Commands

Run from this folder with the bridge's venv (`..\VectorCraft_Scripting\.venv`, Python 3.13):

```powershell
..\VectorCraft_Scripting\.venv\Scripts\python.exe sync_figures.py                       # copy masters + newest 2 dated Inputs per figure into .\figures
..\VectorCraft_Scripting\.venv\Scripts\python.exe linked_figures.py status               # newest complete inputs, missing / unslotted files
..\VectorCraft_Scripting\.venv\Scripts\python.exe linked_figures.py migrate --figures figS8          # one-time: writes <master>__LINKED_REVIEW.pdf + report
..\VectorCraft_Scripting\.venv\Scripts\python.exe linked_figures.py migrate --figures figS8 --apply  # one-time: rewrites the (copied) master, backed up to _BAK/
..\VectorCraft_Scripting\.venv\Scripts\python.exe linked_figures.py update               # every run after new outputs + sync
..\VectorCraft_Scripting\.venv\Scripts\python.exe -m pytest -q tests                     # offline unit tests
```

Options:

- **`sync_figures.py`:**
  - `--dates N|all`: how many dated folders to copy per figure.
  - `--refresh`: replace pilot copies that differ from the source. Old copies go to `figures/_replaced/<time>/`. By default, existing pilot files are kept, so a migrated pilot master survives a re-sync.
  - `--dry-run`: report what would be copied; write nothing.
- **`linked_figures.py`:**
  - `--date YYYY-MM-DD`: pin the inputs folder.
  - `--dry-run`: report what would happen; write nothing.
  - `--rebuild-pdfs`: re-render panel PDFs from their SVGs.

Reports (`before.png`, `after.png`, `report.html`, `report.json`) go to `reports/`. Close a master in the VectorCraft app before running `update` on it.

## Status

- **figS8:** migrated and updated end to end on copies.
- **Next candidates:** listed at the bottom of `figure_manifest.toml`.
- **Moving to the real tree:** once trusted, point `sandbox` and the paths at the real `Figures` folder. That is one deliberate edit.

`reports/_earlier_runs_in_real_tree/` holds the first S8 trials. They were run in the real Figures tree before this folder existed, and were moved here.
