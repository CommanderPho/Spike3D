---
name: Rename flicker to blip
overview: Rename the off-path MAP excursion term from flicker/flick to blip throughout the spatial-subsequence path, leaving context-flickering (PBE / phenotype) names unchanged.
todos:
  - id: core-rename
    content: Rename flick reason/debug/locals to blip in heuristic_replay_scoring.py
    status: completed
  - id: plots-explorer
    content: Update PhoDiba2023Paper v2 plotters and PendingNotebookCode reason colors/legends
    status: completed
  - id: docs-figures
    content: Update subsequence v2 docs and figure scripts; leave context-flickering names untouched
    status: completed
isProject: false
---

# Rename off-path "flicker" to "blip"

Position-only rename. Context switching keeps the word flicker (`pbe_flickering`, `bimodal_flicker_score`, `ContextSwitchPhenotype.flicker`, `is_flickering_pbe`). Do not edit the dated archive notebook, git worktrees, or those context modules.

**intrusion / `intr` stays** for non-member bins inside a kept run.

## Rename map

- Reason code `'flick'` → `'blip'` in `BIN_REASON_DESCRIPTIONS` and every comparison/legend list
- Debug key `flick_by_decoder` → `blip_by_decoder`
- Locals and returns: `flick` / `is_flick` (position masks) → `blip` / `is_blip`; figure stage key `flick_jump` → `blip_jump`
- Prose and plot titles: "flicker(s)" describing a short off-path MAP → "blip(s)" / "off-path blip"
- Figure letter map: `'flick': 'f'` → `'blip': 'b'`; `FLICK_COLOR` → `BLIP_COLOR` in the v2 figure script

## Files

- [heuristic_replay_scoring.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py) — `detect_off_path_intrusions` docstring/tag, non-legacy partition comments (~1389–1431, ~1923), `BIN_REASON_DESCRIPTIONS`, `_v2_find_intrusions`, `_v2_runs_for_decoder` (mask, reason `'blip'`, debug key)
- [PhoDiba2023Paper.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) — heuristic v2 schematic/MAP-step plotters (~16779, ~16884, ~17147–17302)
- [PendingNotebookCode.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PendingNotebookCode.py) — `BIN_REASON_COLOR_DICT` and explorer legend codes only (~8705, ~9200). Leave the context-flickering class docstring (~15106)
- [2026-12-10-spatial-subsequence-v2.md](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/docs/2026-12-10-spatial-subsequence-v2.md) and [2026-12-10-spatial-subsequence-extraction-evaluation.md](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/docs/2026-12-10-spatial-subsequence-extraction-evaluation.md) — off-path flicker wording and code `flick`
- [make_subsequence_v2_figures.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_figures.py) and [make_subsequence_v2_population_benchmark.py](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/docs/figures/2026-12-10_subsequence_v2/make_subsequence_v2_population_benchmark.py)

Existing debug dicts or exported figures that stored reason `'flick'` will not match the new code until recomputed. No CSV column uses this code.
