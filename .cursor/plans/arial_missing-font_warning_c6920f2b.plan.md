---
name: Arial missing-font warning
overview: Illustrator warns about DejaVu Sans because publication SVGs still emit DejaVu for mathtext and some Unicode fallbacks, even though Windows Arial already contains most of those glyphs. Switch every publication figure to Arial where the font can draw the character, and flag the few glyphs Arial cannot render.
todos:
  - id: arial-mathtext-rc
    content: Set publication matplotlib rc so mathtext, minus signs, and fallback use Arial instead of DejaVu Sans
    status: completed
  - id: unicode-delta-labels
    content: Replace publication mathtext labels such as pre-$\Delta$, $P_{Short}$, and $\blacktriangleleft$ with Arial-capable Unicode or drawn markers
    status: completed
  - id: warn-arial-gaps
    content: Warn on remaining glyphs Arial cannot draw, especially decoder-table ◀/▶ and math vector accents
    status: completed
  - id: reexport-note
    content: After the code change, re-export the affected panels and rebuild LinkedFigures finals so Illustrator no longer sees DejaVu Sans
    status: in_progress
isProject: false
---

# Why Illustrator reports missing DejaVu Sans

## Direct answer

Unicode Δ and the mathtext labels **will render in Arial**. On this machine, `C:\Windows\Fonts\arial.ttf` contains:
- `Δ` U+0394, `Σ` U+03A3, `σ`, `μ`, `θ`, `α`, `β`
- `P`, `S`, and the other Latin letters used in `$P_{Short}$`
- Unicode minus `−` U+2212, `≥`, `·`, en dash, `→`, `▲`, `▼`

The warning is not “Arial cannot draw this text.” Matplotlib is writing some glyphs as **DejaVu Sans**, which Illustrator does not have installed. Illustrator then substitutes another font and shows the Missing Fonts dialog.

## Current 2026-12-23 exports that still contain DejaVu

- Figure 2: [`Fig2a.svg`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figures\UneditedSources\Figure 2 - XxC Bar\Inputs\2026-12-23\Fig2a.svg) / `Fig2b.svg` — mathtext `Δ` in `pre-$\Delta$` / `post-$\Delta$`
- Figure 3: [`C_Data.svg`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\LinkedFiguresPilot\figures\UneditedSources\Figure 3 - FRI Scatter\Inputs\2026-12-23\C_Data.svg) — Unicode minus `−2` written as DejaVu even though Arial has U+2212
- Figure 4 / S8 summary bars — mathtext `Δ` and italic `$P_{Short}$` / `$P_{\mathrm{same}}$` / `$P_{\mathrm{opposite}}$`
- Figure 5 occupancy mosaics — panel titles `pre-$\Delta$` / `post-$\Delta$`
- S3 / S4 summary bars from earlier dated folders follow the same mathtext path

Plotly scatters already request Arial. The newer confident-share bars already write `pre-Δ` as one Arial `<text>` node.

## Why matplotlib picks DejaVu

Publication rc sets `font.family: Arial` and `svg.fonttype: none` in [`PhoPublicationFigureHelper.rc_context_kwargs`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py). That does **not** change mathtext. Matplotlib’s default `mathtext.fontset` is `dejavusans`, so any `$...$` is drawn with DejaVu Sans even when Arial is the axes font.

Figure 3’s minus signs are a second fallback: matplotlib often draws `axes.unicode_minus` with DejaVu unless publication rc also forces Arial / ASCII hyphen.

## Arial will work

Use Arial for these publication labels:
- `pre-Δ` / `post-Δ` as Unicode, matching the confident-share bars
- `$P_{Short}$`, `$P_{Long}$`, `$P_{\mathrm{same}}$`, `$P_{\mathrm{opposite}}$` as Arial mathtext or plain italic Arial text
- Figure 3 tick minuses
- Figure 5 titles
- Figure 2 bar subgroup labels

## Arial will not work — warnings

These glyphs are missing from Windows Arial (`get_char_index == 0`):

- `◀` U+25C0 and `▶` U+25B6. Used by the decoder place-cell count table headers (`Long◀`, `Long▶`, …) in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py). That code already switches those labels to DejaVu Sans on purpose.
- `◂` U+25C2 and `▸` U+25B8. Same missing-triangle family.
- Combining vector accent U+20D7. `$\\vec{x}$` cannot be composed from Arial alone.

Arial **does** contain the pointer triangles `◄` U+25C4 and `►` U+25BA. Those are usable substitutes if the decoder-table / legend direction marks can change shape slightly. Otherwise keep those marks as drawn paths, not DejaVu text.

Figure 5 Long/Short legends currently say `Long` / `Short` with no triangles. The mathtext legend helper `_format_publication_decoder_legend_label` still maps `long_LR` to `Long$\blacktriangleleft$`. If that helper is used in an exported legend, Arial cannot draw `\blacktriangleleft` / `\blacktriangleright`.

## Proposed fix

Keep publication text as real SVG `<text>` (`svg.fonttype='none'`), and stop emitting DejaVu for glyphs Arial already has.

1. In `PhoPublicationFigureHelper.rc_context_kwargs` and `get_figure2_bar_style`, set:
   - `mathtext.fontset = custom`
   - `mathtext.rm / it / bf / default = Arial` (Arial Italic / Bold if those faces exist)
   - `axes.unicode_minus = False` for publication exports, or keep Unicode minus but force Arial
   - no DejaVu fallback for publication mathtext
2. Replace publication `pre-$\Delta$` / `post-$\Delta$` with Unicode `pre-Δ` / `post-Δ` in Figure 2, Figure 4/S3/S4/S8 summary bars, and Figure 5 titles.
3. Apply the same Arial mathtext/Unicode treatment to the other matplotlib publication figures, not only Artboard 5.
4. For glyphs Arial cannot draw:
   - decoder-table `◀` / `▶`: warn, then either switch to Arial `◄` / `►` or draw triangle paths
   - `$\\vec{x}$`: warn, then keep the existing vector-polygon / drawn accent path rather than DejaVu mathtext
5. After the code change, re-export Figure 2 / 3 / 4 / 5 / S3 / S4 / S8 panels and rebuild LinkedFigures finals.

No notebook edits unless a figure title is hard-coded there. Do not run tests unless asked.
