---
name: Flatten supplemental masters
overview: Move supplemental main figure PDF/SVG masters to top-level Figures/, keep panel Inputs nested, and update LinkedFiguresPilot plus the FULL_ARCHIVE notebook so both the Dropbox paper tree and the testing tree keep their current masters.
todos:
  - id: move-deploy-masters
    content: Move Dropbox paper supplemental masters to top-level Figures/, replacing symlinks with the current nested paper files
    status: completed
  - id: move-testing-masters
    content: Move LinkedFiguresPilot testing and Dropbox _SCRATCH testing masters to each tree root without overwriting them with Dropbox paper files
    status: completed
  - id: update-linkedfigures
    content: Update figure_manifest.toml, copy_dropbox_figures.py, linked_figures comments, and LinkedFiguresPilot README for top-level S masters
    status: completed
  - id: update-notebook-s7
    content: Point FULL_ARCHIVE S7 compose writes at top-level Figures/ while leaving Inputs and example bundles nested
    status: completed
  - id: document-move
    content: Document the old nested to new top-level paths in Figures/README.md and the prepub checklist
    status: completed
isProject: false
---

# Flatten supplemental masters to Figures/

Move each supplemental **main** figure file to the same level as `Artboard 1.pdf`. Leave `UneditedSources/Figure S…/` in place for panel `Inputs/`, tables, example bundles, and review copies.

The two trees stay separate: Dropbox keeps the current paper masters; [`EXTERNAL/LinkedFiguresPilot/figures`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/figures) keeps its already-migrated testing masters. Do not copy testing S2/S8 over Dropbox.

## Target layout

Dropbox [`Pho Diba Paper 2023/Figures`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/Figures) currently has top-level **symlinks** for S1–S4, S6, S8, and the S7 SVG. After the move those names are real files:

- `figS1_ExperimentalSetup.pdf`
- `figS2_Map-BasedContextDecoderWalkthru.pdf`
- `figS3_TimeBinDurationOnDecodingPerform.pdf`
- `figS4_Anticipation.pdf`
- `figS6_ HeuristicForDetectingSpatialReplay.pdf` (keep the space)
- `figS7_HeuristicSubsequencesAlgorithm.pdf` (already a real top-level file)
- `figS7_HeuristicSubsequencesAlgorithm.svg` (LaTeX still includes this; nested target is currently missing)
- `figS8_EffectHeuristicFiltering_perTimeBin.pdf`
- `figS9 - Effect of Heuristic-filtering perEpoch.pdf` (nested today; not in the paper checklist)

Keep nested: `Inputs/`, S1 session tables, S6 source art, S7 example bundles, `*__LINKED_REVIEW.pdf`, and existing nested `_BAK/` history.

```mermaid
flowchart LR
  notebook[Notebook panel export] --> inputs["UneditedSources/Figure S*/Inputs/date"]
  notebookS7[S7 compose] --> topMaster["Figures/figS7_....pdf and .svg"]
  inputs --> linked[LinkedFiguresPilot]
  topMaster --> linked
  otherMasters["Figures/figS1-S6 S8 S9.pdf"] --> linked
  linked --> latex["LaTeX ../Figures/figS*"]
```

## File move procedure

Do this independently in:

- Dropbox deploy: `Pho Diba Paper 2023/Figures`
- Testing tree: `EXTERNAL/LinkedFiguresPilot/figures`
- Dropbox scratch testing copy: `Figures/UneditedSources/_SCRATCH/LinkedFiguresPilot/figures` (same layout as testing)

For each supplemental master:

1. Record size and SHA256 of the nested real file and of any top-level symlink/file.
2. If the top-level name is a symlink, remove the symlink only.
3. Move the nested real master to the top-level name. If a real top-level file already exists and matches (S7 PDF), keep it and remove the nested duplicate.
4. Confirm the top-level file is a real file, the nested master is gone, and `Inputs/` is untouched.
5. Do not overwrite a testing master with the Dropbox paper file, or the reverse.

S7 SVG: the Dropbox top-level name is a broken symlink and the nested SVG is missing. Remove the broken symlink. The next FULL_ARCHIVE S7 compose will write the real SVG at top-level. Do not invent a replacement SVG.

After the move, `linked_figures.py` `backup_master` will write new backups to the tree-root `_BAK/` because the master now lives there. Leave old nested `_BAK/` folders as history.

## Code and docs

**[`figure_manifest.toml`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/figure_manifest.toml)**
- Set each S `master` to the top-level filename.
- Drop redundant `published =` lines; `master` is now the paper name.
- Keep each `inputs = "UneditedSources/Figure S…/Inputs"`.
- Update the header comment that currently says S masters live under `UneditedSources/`.
- Point figS7 at `figS7_HeuristicSubsequencesAlgorithm.pdf`.

**[`copy_dropbox_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/copy_dropbox_figures.py)**
- Copy top-level `Figures/*.pdf` to the same top-level names. After the move they are real files, so stop resolving S masters into nested paths.
- Also copy a top-level S7 SVG if present, so the testing tree can see the published SVG.
- Stop treating leftover `UneditedSources/*/*.pdf` as masters. Keep refreshing a notebook-written S7 master only if it is the top-level PDF.
- Leave `Inputs/` mirroring unchanged.

**[`linked_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/linked_figures.py)**
- Keep `published` / symlink handling; it still works when `master` is the real top-level file.
- Update module comments that describe S masters as nested symlinks.

**Docs to update explicitly**
- [`EXTERNAL/LinkedFiguresPilot/README.md`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/README.md): S masters are real top-level files; Inputs stay nested.
- [`Figures/README.md`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/Figures/README.md): working masters, including supplementals, live in the Figures root.
- [`FIGURES_FINAL_PREPUB_CHECKLIST.md`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/FIGURES_FINAL_PREPUB_CHECKLIST.md): keep the existing top-level paths; retitle `## Symlinked paths:` because those names are no longer symlinks.
- Add a short dated move note in the Figures README listing old nested path → new top-level path.

**LaTeX**
- [`LaTeX/PhoDibaPaperFigures.tex`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/LaTeX/PhoDibaPaperFigures.tex) already includes `../Figures/figS*.pdf` and the S7 SVG. Leave those include paths.
- [`convert_figures_docx_to_latex.ps1`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/LaTeX/convert_figures_docx_to_latex.ps1) already prefers top-level `Figures/<name>`. Keep the UneditedSources recurse as a fallback only.

**Notebook**
- Edit only [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb).
- Keep `figS7_export_folder` / `figS7_dir` on the nested S7 folder for Inputs and example bundles.
- Change the S7 compose call so `vstack_publication_subfigures(...)` writes `figS7_HeuristicSubsequencesAlgorithm.pdf` and `.svg` to top-level `Figures/`.
- Leave S1/S2/S3/S8/S9 panel export folders nested.
- Do not edit `PhoDibaPaper2024.ipynb`.

**VectorCraft_Scripting**
- Master open paths in the VectorCraft notebook already use top-level `Figures/figS*.pdf`. Inputs paths stay nested.
- Leave the superseded layer-replacement helpers and `VectorCraft_Scripting.ipynb` unchanged except for any comment that still says S masters live nested.
- Do not edit `PhoDibaPaper2024.ipynb`.

**Tests**
- Existing symlink tests can stay; they cover general symlink behavior, not the paper layout.
- Update [`test_sync_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/tests/test_sync_figures.py) only if `master_copies` behavior changes in a way the current Artboard 4 fixture no longer covers. Do not run tests unless asked.

## Safety checks after the move

- Top-level S files are real files, not symlinks.
- Nested `Inputs/` folders and S1/S6/S7 source files are unchanged.
- Testing S8/S2 hashes still match the pre-move testing masters, not the Dropbox paper masters.
- Dropbox S8/S2 hashes still match the pre-move paper masters.
- Manifest `master` paths resolve in both `testing` and `deploy`.
- LaTeX include paths still exist, except the currently missing S7 SVG until the notebook regenerates it.
- Do not run `linked_figures.py build`, notebook exports, or tests unless asked.

## Out of scope

- Relinking S6 placed-art paths inside the PDF. Those links are relative to `UneditedSources/Figure S6…/` and should still resolve if that folder stays. If a later verify reports missing S6 links, relink then.
- Promoting testing masters onto Dropbox.
- Moving panel Inputs or flattening `UneditedSources/` itself.
