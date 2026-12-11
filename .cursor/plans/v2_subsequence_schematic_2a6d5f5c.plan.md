---
name: V2 subsequence schematic
overview: Add one publication figure function that explains heuristic-v2 subsequence finding with a short worked example per rule, drawn from the real extractor and styled like the other PhoDiba2023 figures.
todos:
  - id: add-schematic-fn
    content: "Add plot_heuristic_v2_subsequence_schematic to PhoDiba2023Paper.py: nested synthetic examples, assertions against extract_spatial_subsequences(algorithm='v2'), five publication-styled panels, SVG save."
    status: completed
  - id: write-svg
    content: Call the function once to write the SVG under Figures/UneditedSources/Figure - Heuristic V2 Subsequence/.
    status: completed
isProject: false
---

# Heuristic-v2 subsequence schematic

Add `plot_heuristic_v2_subsequence_schematic` at the end of [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py), after `plot_map_based_context_decoder_walkthru`. One new module-level function. The synthetic traces and panel drawers stay nested `_subfn_*` helpers inside it. No change to the algorithm in [`heuristic_replay_scoring.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py), and no edit to the December docs script.

The figure is a methods schematic a computational neuroscientist can read top to bottom. Each panel is one decision, on a trace short enough that the decision is the only thing in the panel. Every mark is the output of `SpatialSubsequenceExtraction.extract_spatial_subsequences(..., algorithm='v2', return_debug=True)` with the production defaults (optional spike, mass, speed, duration, displacement, and linearity gates left unset). If a hand-built trace does not produce the labeled outcome, the positions are corrected until it does. The function raises rather than drawing a label the extractor disagrees with.

## What the panels teach

Defaults drawn on the figure: position-likeness ≥ 0.55 (`0.4 * sharpness + 0.6 * locality`), 10.7 cm (5% of a 214 cm long track), jump 60 cm, still longer than 0.10 s (4 bins of 25 ms; exactly 4 bins is kept), at least 3 bins, gaps of 1–2 bins stay inside a sweep and a gap of 3 bins splits it. Time axes are in seconds, plain decimal ticks.

```mermaid
flowchart TD
  posterior[Decoded posterior] --> peak[A. Tight peak]
  peak --> editTrace[B. Bridge, drop off-path bins, cut a jump, drop a dwell]
  editTrace --> turn[C. End the sweep at a reversal]
  turn --> keepSweep[D. At least 3 bins and a range above 10.7 cm]
  keepSweep --> joint[E. Overlap every member, then count a copied path once]
```

- **A. A time bin is kept only when its posterior is a tight peak.** Two single-bin posteriors along the track: a narrow peak with its MAP marked, and a flat posterior with no position. Labels come from the real position-likeness score against 0.55.
- **B. The remaining positions are joined, dropped, or cut.** Four small traces:
  - Positions with a 2-bin hole and a 3-bin hole. `_finite_segments` keeps the short hole inside one sweep and starts a new sweep at the long hole. The short hole is drawn as a dotted connector.
  - The docstring flicker `[50, 62, 73, 85, 175, 96, 108, 119]`: 175 cm is off the line through its neighbors and is left out; the ramp stays one sweep.
  - A step larger than 60 cm (about 55 cm then 130 cm). Two separate polylines with a cut between them.
  - A rise, then six bins that stay within 10.7 cm for longer than 0.10 s, then a rise. The dwell is removed and the two rises are separate.
- **C. A reversal starts a new sweep.** The docstring series `[50, 57, 64, 71, 78, 85, 90, 83, 76, 69, 62]`. The upward sweep includes the furthest point (90 cm). The return, drawn dashed, starts on the next bin. Annotation: once the path falls more than 10.7 cm from that furthest point, the sweep ends there and the return is a second sweep. Direction is black solid versus black dashed, so blue and red stay reserved for decoders.
- **D. A sweep is kept only when it changes position.** Three traces, labeled from the extractor’s reason codes in plain words:
  - Two bins, 30 cm apart: fewer than 3 bins.
  - A zigzag whose positions stay inside 8 cm (path length about 40 cm): rejected because the range is within 10.7 cm. A bracket shows the range. This is the span test, not path length.
  - Five bins from 20 cm to 80 cm: kept.
- **E. Accepted sweeps become one event only when each one overlaps all the others; a copied path counts once.** Left: interval bars from a real joint grouping. `long_LR` covers the whole window, `short_LR` overlaps only the beginning, `short_RL` overlaps only the end, and the gap between those two is more than 2 bins. Outcome drawn from `_v2_joint_group_runs`: event 1 is `long_LR` with `short_LR`; event 2 is `short_RL` alone, even though it overlaps `long_LR`. Right: position versus time for the same window of time, `long_LR` and `long_RL` on the same positions (count once; `redundant_with` set) and `short_LR` on a distant path (count both). Decoder colors match the walkthru: `long_LR` `#0099ff`, `long_RL` `#1b115a`, `short_LR` `#f51616`, `short_RL` `#891111`.

A 5 pt footer lists the thresholds and states that the optional gates are not applied. Internal reason strings (`pli`, `trv`, `flick`, and the rest) stay in the assertions, not on the art.

## Publication styling

Match [`PhoPublicationFigureHelper.get_figure2_bar_style(prepare_for_publication=True)`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) and the paper folder size rules in [`Figures/README.md`](E:\Dropbox%20(Personal)\Active\Kamran%20Diba%20Lab\Pho-Kamran-Meetings\Pho%20Diba%20Paper%202023\Figures\README.md):

- `figsize=(6.5, 7.8)` inches, under the 6.5 × 8 in page.
- Arial. Panel letters 10 pt. The one-line rule above each panel 9.087 pt. Axis labels and ticks 8.077 pt. Callouts and the footer 5 pt.
- Axes linewidth 0.75 pt, tick length 3.5 pt, no top or right spines. White background. Text color `#231F20` / `#2E2E2E`.
- `pdf.fonttype` and `ps.fonttype` 42, `svg.fonttype` `'none'`.
- Save with `savefig_svg_semantic` (transparent SVG, text kept as text). Optional PNG at 220 dpi when `write_png=True`.

Signature, one line:

```python
def plot_heuristic_v2_subsequence_schematic(save_path: Optional[Union[str, Path]] = None, figsize: Tuple[float, float] = (6.5, 7.8), write_svg: bool = True, write_png: bool = False) -> Tuple[Any, Dict[str, Any]]:
```

`save_path=None` returns the figure and does not write. The implementation call writes:

`E:\Dropbox (Personal)\Active\Kamran Diba Lab\Pho-Kamran-Meetings\Pho Diba Paper 2023\Figures\UneditedSources\Figure - Heuristic V2 Subsequence\heuristic_v2_subsequence_schematic.svg`
