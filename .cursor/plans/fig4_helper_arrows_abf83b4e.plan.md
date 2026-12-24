---
name: Fig4 helper arrows
overview: Record the two Figure 4 Short/Long helper-arrow positions from the edited Dropbox master, then have linked_figures place those named groups on the linked Fig4 master so they appear in the built finals.
todos:
  - id: manifest-overlays
    content: Record Fig4a/Fig4b ShortLongArrowAxis_y bounds on the fig4 manifest entry and load them into FigureSpec
    status: completed
  - id: place-arrows
    content: Place or create the named arrow groups during Fig4 layout, including the up-to-date layout check
    status: completed
  - id: verify-docs
    content: Verify arrow presence/bounds and document the Fig4 overlay behavior in the LinkedFiguresPilot README
    status: completed
isProject: false
---

# Figure 4 helper arrows in linked_figures

The Dropbox master [`Figures/Artboard 4.pdf`](E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/Pho Diba Paper 2023/Figures/Artboard 4.pdf) now has the two helper groups on `TemplateLayer`. The linked testing master [`EXTERNAL/LinkedFiguresPilot/figures/Artboard 4.pdf`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/figures/Artboard 4.pdf) does not: it still has the older unnamed `ShortLongArrowAxis_y` groups on hidden `Layer 14`, and `TemplateLayer` currently holds `slot:F4_all_summary`. Copying the Dropbox file over the linked master would undo the slot migration, so the arrows will be added programmatically.

## Saved positions

Read from the edited Dropbox master (rotation 180°, same size as the existing arrow art):

- `Fig4a_ShortLongArrowAxis_y`: x=`329.6570829146371`, y=`28.69465443605324`, w=`6.519012451171875`, h=`77.9169921875`
- `Fig4b_ShortLongArrowAxis_y`: x=`329.48107278280116`, y=`178.18401091864`, w=`6.519012451171875`, h=`77.9169921875`

These sit on the right edge of the Laps/PBEs scatters. Linked scatter slots are already at essentially the same place (`slot:F4_laps_scatter` at y=`0.63`, `slot:F4_pbes_scatter` at y=`150.12`).

## Store them on the fig4 template

Add the two overlays to the `fig4` entry in [`EXTERNAL/LinkedFiguresPilot/figure_manifest.toml`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/figure_manifest.toml), and load them through `FigureSpec` in [`EXTERNAL/LinkedFiguresPilot/linked_figures.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/linked_figures.py). Slot links stay coordinate-free; these overlays are the exception, because they are master decorations rather than generated panels.

## Place them during Fig4 update/build

In `apply_fig4_layout` (and treat missing/misplaced arrows as `fig4_layout_needs_update`, so an otherwise up-to-date Fig4 still gets them):

1. If a named group is already present, move it to the saved bounds.
2. If it is missing, duplicate the matching in-master `ShortLongArrowAxis_y` art (same 6.52 x 77.92 pt, 180° groups already on hidden `Layer 14`), rename it, and place it.
3. Put the printable copies on `Layer 2` with the scatter slots. Do not put them on the linked master's `TemplateLayer`, because that layer currently holds the combined summary slot.
4. Leave the hidden `Layer 14` originals hidden.
5. Keep `artboard.fitToArt`; the arrows sit inside the scatter width, so the artboard should not grow.

`build` already embeds the updated master into `_final`, so the arrows will appear in the finished Figure 4 PDF. Default tree remains `testing`. The same code path applies later with `--tree deploy`.

## Verify

Extend Fig4 verification so each named arrow is present, visible, and within the existing bounds tolerance of the saved rect. Update the Fig4 note in [`EXTERNAL/LinkedFiguresPilot/README.md`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/EXTERNAL/LinkedFiguresPilot/README.md).

Do not rewrite the Dropbox master in this step, and do not run a build unless asked. VectorCraft currently has documents open, so a later `update`/`build` will need the app closed or `--force`.
