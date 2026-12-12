---
name: Panel A heatmap
overview: Rewrite schematic panel A to a single-decoder decoded-posterior heatmap with MAP overlaid and position-like failures marked on those bins—no separate 1D probability curve columns.
todos:
  - id: rewrite-panel-a
    content: Replace three curve columns with long_RL posterior heatmap + MAP overlay + red PLI-fail marks/callouts; bump panel A height; trim obsolete extras.
    status: completed
isProject: false
---

# Panel A: posterior heatmap + MAP + PLI marks

## Goal
Replace the three panel-A probability-curve columns in [`plot_heuristic_v2_subsequence_schematic`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) with one decoder’s decoded posterior heatmap. Draw the MAP trajectory on top of that heatmap, and mark bins that fail the position-like gate.

## Layout (panel A only)
- One wide axes spanning panel A (not 3 columns).
- Decoder: `long_RL` (same as the current kept-peak example; has both kept and PLI-fail bins in the epoch86 bundle).
- Heatmap: `posterior_by_decoder[dec]` via `imshow(..., origin='lower', aspect='auto', interpolation='nearest', cmap='gray_r', vmin=0.0)` matching [`SpatialSubsequenceExtraction` debug export](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py) (~5216–5217).
- Extent in real units: time from `dbg['time_bin_edges']` (already shifted to PBE-relative seconds) × position from `x_edges` / `xbin`, so later panels stay in seconds/cm.
- Overlay MAP: plot `raw_map_by_decoder[dec]` vs time-bin centers as a thin line + markers (`fg` / decoder color).
- PLI failures: bins with `score_by_decoder[dec] < cutoff` (reason `pli`). Mark those MAP points in red (`#C62828`) and leave kept/passing MAP points in foreground. Optionally draw a light red vertical band over each failing bin (low alpha) so the ruled-out columns read even when MAP is NaN-looking.
- Short callout (5 pt): e.g. `position kept` near a passing bin and `no position` / red near a failing bin—labels from real scores, not synthetic curves.
- Y label `position (cm)`; x label in seconds from PBE start (compact ticks). Increase panel A slot height slightly (e.g. `0.100` → `~0.145`) so the heatmap is readable; leave B–E unchanged.

## Code changes (minimal, same function)
In [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) `plot_heuristic_v2_subsequence_schematic`:

1. Drop panel-A setup that builds `peak_posterior` / `flat_posterior` / `diffuse_posterior` and the three-column draw block (~17333–17343 and ~17530–17558).
2. Keep a single `panel_a_dec = 'long_RL'` plus assertions that at least one bin passes and one fails PLI on that decoder.
3. Draw one axes with heatmap + MAP + PLI marks as above.
4. Trim `extras` keys that only existed for the three curve examples (`score_flat`, `score_diffuse`, `flat_*`, `diffuse_*`); keep `peak_dec`/`peak_bin` or rename to `panel_a_dec` plus passing/failing example bin indices used for callouts.

## Explicitly not in this pass
- No separate probability-density curve columns.
- No multi-decoder stack.
- No change to panels B–E or to the extractor.