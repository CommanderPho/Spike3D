---
name: Dropbox data-only figures
overview: Keep LinkedFiguresPilot code in Spike3D, put only working masters, overlays, and finals in a short Dropbox folder, and leave the live paper masters in Figures/. Do not recopy the whole pilot folder or any old backups/temporaries.
todos:
  - id: copy-working-data
    content: Create Dropbox Figures/LinkedFiguresPilot and copy working masters, overlays, and finals from the Spike3D tree
    status: completed
  - id: retarget-pipeline
    content: Point the testing tree, overlays, and Inputs at the new Dropbox/paper locations without copying Inputs
    status: completed
  - id: update-docs-layout
    content: Document that code stays in Spike3D and Dropbox holds only working masters, overlays, and finals
    status: completed
  - id: remove-stale-copies
    content: Remove the stale _SCRATCH full pilot and the local Spike3D figures/overlays data after hash checks
    status: completed
isProject: false
---

# Keep LinkedFiguresPilot code in Spike3D; Dropbox holds data only

Do not copy the whole `LinkedFiguresPilot` folder to Dropbox again. The earlier copy failed because nested `_SCRATCH/.../_BAK` and `_replaced` paths exceeded Dropbox/Windows path limits (scratch paths already reach 322 characters). Do not transfer `_BAK`, `_replaced`, `_sync_log.json`, `*__LINKED_REVIEW.pdf`, or any other old temporaries.

Code, manifest, tests, and docs stay in [`EXTERNAL/LinkedFiguresPilot`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot). Dropbox keeps only the working artifacts.

## Split of responsibilities

**Spike3D keeps**
- `linked_figures.py`, `copy_dropbox_figures.py`, `figure_manifest.toml`, `README.md`, `tests/`

**Dropbox keeps**
- Live paper masters: already at [`Pho Diba Paper 2023/Figures`](E:/Dropbox%20(Personal)/Active/Kamran%20Diba%20Lab/Pho-Kamran-Meetings/Pho%20Diba%20Paper%202023/Figures) (`Artboard *.pdf`, `figS*.pdf`)
- Notebook panel Inputs: already at `Figures/UneditedSources/<Figure>/Inputs/`
- Working/testing data in a new short folder: `Figures/LinkedFiguresPilot/`
  - working master PDFs at that folder’s top
  - `overlays/fig4/*.svg`
  - `_final/`

**Do not put in Dropbox**
- Python, TOML, tests, README
- A second copy of `UneditedSources/*/Inputs`
- `_BAK/`, `_replaced/`, `_sync_log.json`, `*__LINKED_REVIEW.pdf`, and any other old temporaries
- The stale full pilot at `Figures/UneditedSources/_SCRATCH/LinkedFiguresPilot`

Working masters currently match each other and still differ from the live paper files for Artboard 4, S2, and S8. Copy the Spike3D working masters, not the paper masters.

```mermaid
flowchart LR
  code["Spike3D LinkedFiguresPilot code"] --> work["Dropbox Figures/LinkedFiguresPilot working masters"]
  paperInputs["Dropbox Figures/UneditedSources Inputs"] --> work
  overlays["Dropbox overlays"] --> work
  work --> finals["Dropbox _final"]
  paperMasters["Dropbox Figures paper masters"] -.-> deploy["deploy tree only"]
```

## Dropbox working folder

Create:

`E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/Pho Diba Paper 2023/Figures/LinkedFiguresPilot/`

Copy from the current Spike3D tree, which is the complete working set:

- top-level working masters from `EXTERNAL/LinkedFiguresPilot/figures/*.pdf`, excluding `*__LINKED_REVIEW.pdf`
- `figures/_final/` → `LinkedFiguresPilot/_final/`
- `overlays/` → `LinkedFiguresPilot/overlays/`

Do not copy `_BAK/`, `_replaced/`, `_sync_log.json`, review PDFs, or `figures/UneditedSources/`. Those Inputs are already in the paper `Figures/UneditedSources/` tree.

After the copy, confirm the working-master hashes still match the Spike3D copies, especially Artboard 4, S2, and S8.

## Code changes

**[`figure_manifest.toml`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/figure_manifest.toml)**
- Point `testing` at the Dropbox working folder.
- Keep `deploy` as the live paper `Figures/` folder.
- Resolve each figure’s `inputs` against the paper `Figures/` root, not the working-master folder.
- Resolve overlay `file =` paths against the Dropbox working folder.

**[`linked_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/linked_figures.py)**
- Allow Inputs to live in the paper `Figures/` tree while masters live in `Figures/LinkedFiguresPilot/`.
- Keep the sandbox check, but treat the paper Figures folder as the allowed Inputs root for the testing tree.
- Keep `reports/` beside the Spike3D code, git-ignored. Reports were not in the Dropbox keep-list.
- After the masters move, slot links still contain absolute paths into the old Spike3D or `_SCRATCH` trees. The next `update`/`build` must relink them to the paper Inputs.

**[`copy_dropbox_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/copy_dropbox_figures.py)**
- Stop mirroring Inputs into the working tree.
- Copy or refresh working masters from the paper masters only when the working copy is still the unmodified paper file, same keep-unless-`--refresh` rule as now.
- Default dest becomes the Dropbox working folder.

**Docs**
- Update the LinkedFiguresPilot README and `Figures/README.md` to say code lives in Spike3D and Dropbox keeps only working masters, overlays, and finals.
- Future `backup_master` writes can still create a new `_BAK/` beside a working master during an update. Those new backups are disposable and are not part of the kept Dropbox set.

Notebooks already import the Spike3D code path. Leave those import paths unchanged.

## Cleanup after the new folder is verified

1. Delete the stale full copy `Figures/UneditedSources/_SCRATCH/LinkedFiguresPilot` and `LinkedFiguresPilot.7z` if present.
2. Remove the local Spike3D `figures/` and `overlays/` data after the Dropbox copies match, including leftover `_BAK/`, `_replaced/`, and review PDFs. Keep Spike3D `reports/`.
3. Leave `EXTERNAL/2026-12-24_LinkedFiguresPilot.7z` unless you want that archive removed too.

Do not run `linked_figures.py build` or tests unless asked. After the path change, a later build is required before the working masters’ slot links point at the paper Inputs again.
