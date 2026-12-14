---
name: Clean PhoDiba2023Paper
overview: "Whole-file cleanup of PhoDiba2023Paper.py: dedupe literal duplicate imports, delete large commented-out archives, and remove symbols with zero live references (plus methods explicitly tagged UNUSED)—without stripping imports that merely look unused."
todos:
  - id: phase1-comments
    content: "Delete large # commented-out archives (P0 L7476-7681, then P1-P3 scraps)"
    status: completed
  - id: phase2-imports
    content: Dedupe/merge literal duplicate module-level imports only; no unused-import stripping
    status: completed
  - id: phase3-dead
    content: Delete SAFE_DELETE + UNUSED-tagged methods + unfinished orphans after final Grep verify
    status: completed
  - id: phase4-verify
    content: Grep confirm removals; ensure Figure5/accessors/publication entry points intact
    status: completed
isProject: false
---

# Clean unused code in PhoDiba2023Paper.py

## Constraints
- File: [`pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) (~18.5k lines)
- **Imports:** dedupe/merge literal duplicates only. Do **not** remove imports that only look unused (workspace rule).
- **Keep:** publication entry points (`Figure5`, `PaperFigureTwo`, `PhoPublicationFigureHelper`, `main_complete_figure_generations`, heuristic V2 plotters, etc.), all `@register_dataframe_accessor` classes, pickle-facing types (`TrackAssignment*`, `LinearRegressionOutput`, `SingleBarResult` re-exports).
- **Preserve** user-written comments that document live code; only delete commented-out *code* blocks.
- Minimal edits; no wholesale rewrite / move-to-new-modules (out of scope). Autoreload cost will drop only modestly (~500–800 lines); heavy import graph remains.

## Phase 1 — Commented-out code (~400–450 lines)

Delete contiguous `#` archives, largest first:

1. **L7476–L7681** (~206 lines) — module-level notebook paste (“Old Bootstrapped Extrema Bins” + hierarchical bootstrapping) between live `PrePostDeltaDistributionComparison` usage and `MostLikelyDecoderDataframeAccessor`
2. In-method pastes: L3956–L3988 (OLS console dump), L13473–L13508 (alt scatter), L6770–L6830 (Figure S8 experiments), L13124–L13147 / L13099–L13111, L16120–L16142, L15874–L15893, L16262–L16271, L16097–L16107, L15376–L15397, Figure1/UI scraps (L11003–L11012, L11209–L11217, L11245–L11258, L11322–L11336), and related Priority 2/3 scraps from the inventory

Do **not** strip docstrings that contain `#` example text.

## Phase 2 — Import dedupe (~25–32 lines)

Consolidate module-level duplicates into the earliest header import; remove mid-file exact re-imports of already-bound names:

- `deepcopy` (×3), `np`/`pd` (×3–4), `typing` subsets, `attrs` `define`/`field`/`Factory`
- `UserAnnotationsManager`, `UnpackableMixin`, `IdentifyingContext` / `DisplaySpecifyingIdentifyingContext`
- Plotly `go`/`pio`/`PlotlyHelpers`, `LoadedPosteriorContainer`/`Assert`, merged `LongShortTrackComputations` + `indexing_helpers` / `data_exporting` same-module lines
- Collapse notebook-style paste blocks at ~71–75, ~662–673, ~2533–2534, ~5980 vs ~13862 (keep first-use-only bindings; leave lazy *new* mid-file imports that introduce symbols not yet imported)

Leave intentional method-local lazy imports that pull *new* heavy deps only when a method runs, unless they are exact duplicates of already-imported names (then remove the redundant inner line).

## Phase 3 — Dead live symbols

**Delete (zero live refs):**

| Symbol | Approx. lines |
|--------|----------------|
| `run_main` | 652–654 |
| `build_shared_sorted_neuronIDs` | 10924–10978 |
| `build_single_time_bin_size_dfs` | 13820–13859 |

**Delete (explicitly tagged UNUSED):**

| Symbol | Location |
|--------|----------|
| `HierarchicalSessionInventory.build_original_df_dict_hierarchy_inventory_figure` | ~971–1039 |
| `linear_fit` | ~3919–3940 |
| `run_interrupted_timeseries_analysis` (incl. OLS paste) | ~3943–3989 |

**Delete unfinished/orphaned with no code call sites** (docs/md mentions only):

| Symbol | Notes |
|--------|--------|
| `SpecificPrePostDeltaScatter` | unfinished; never instantiated |
| `LongShortFRRegression` | only mentioned in paper `.md` / docstring |
| `_plot_recreated_figure` | tagged UNFINISHED; no call sites |
| `DataframeFilterPredicates` | empty stub enum-like; no usages |

Re-verify each name with workspace Grep (`.py`/`.ipynb`/`.ipy`) immediately before deletion. If any live call site appears, keep it.

## Phase 4 — Sanity

- Grep that removed symbols have no remaining references
- Confirm pandas accessors and `Figure5` / `PaperFigureTwo` / export paths untouched
- No tests/smoke runs unless you ask (workspace rule)

```mermaid
flowchart TD
  invent[Inventory_done]
  comments[Phase1_delete_comment_blocks]
  imports[Phase2_dedupe_imports]
  dead[Phase3_delete_dead_symbols]
  verify[Phase4_grep_verify]
  invent --> comments --> imports --> dead --> verify
```
