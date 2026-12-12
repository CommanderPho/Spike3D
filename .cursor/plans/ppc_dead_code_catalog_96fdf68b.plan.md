---
name: PPC dead code catalog
overview: Produce a high-confidence, machine-readable catalog of abandoned whole modules/classes/analyses in pyPhoPlaceCellAnalysis only—no deletions yet—so a later script can remove them.
todos:
  - id: harvest-markers
    content: Harvest UNUSED/_OLD filenames and @function_attributes/@metadata_attributes UNUSED|UNFINISHED|DEPRICATED|NOT_USED|_DEP_ tags under PPC src/
    status: completed
  - id: refcheck-triage
    content: Resolve symbols, reference-check vs PPC+Spike3D, classify safe_delete / review_pickle_compat / exclude
    status: completed
  - id: write-catalog
    content: Write Spike3D/scripts/catalogs/ppc_dead_code_catalog.json (entries + excluded audit list); no source deletions
    status: completed
isProject: false
---

# Catalog abandoned PPC code for later removal

## Scope
- Scan **[pyPhoPlaceCellAnalysis](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis)** only (`src/pyphoplacecellanalysis/`).
- **Catalog only** — write a JSON inventory; do not delete or edit source yet.
- High confidence only: **whole abandoned modules, classes, or analyses** that never landed and have **no real external use**. Not TODOs inside live code, not untaken branches, not partial methods on active widgets.

## Deliverable
Write curated catalog to:

[`Spike3D/scripts/catalogs/ppc_dead_code_catalog.json`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/Spike3D/scripts/catalogs/ppc_dead_code_catalog.json)

Schema (one entry per removable unit):

```json
{
  "version": 1,
  "scope": "pyPhoPlaceCellAnalysis",
  "entries": [{
    "id": "heuristic_replay_scoring.InversionCount",
    "kind": "module|class|function",
    "path": "src/pyphoplacecellanalysis/.../file.py",
    "symbol": "InversionCount",
    "start_line": 6915,
    "end_line": null,
    "tags": ["UNUSED"],
    "confidence": "high",
    "reason": "abandoned analysis class; zero external refs",
    "refs_outside_def": 0,
    "action": "safe_delete"
  }]
}
```

`action` values:
- `safe_delete` — module/class/function with zero external refs
- `review_pickle_compat` — deprecated `ComputedResult` / registered computation that may still deserialize from old pickles
- `exclude` — tagged but still used or only a soft WIP on live code (kept out of removal list, optionally logged in a sidecar `excluded` array for audit)

## Inclusion rules (must pass all)
1. **Seeded by explicit markers** (not static “never imported” alone):
   - Filename: `UNUSED_*`, `*_UNUSED.py`, `_OLD_*`
   - `@function_attributes` / `@metadata_attributes` tags containing `UNUSED`, `UNFINISHED`, `DEPRICATED`/`_DEPRICATED`/`TO_DEPRICATE`, `NOT_USED`, and/or `short_name` starting with `_DEP_`
2. **Unit size**: whole **module**, whole **class**, or a **standalone analysis entrypoint** (top-level / classmethod that is itself an abandoned experiment)—not a one-line TODO helper inside a live class.
3. **Reference check**: symbol (and import path) has **zero non-definition refs** in pyPhoPlaceCellAnalysis + Spike3D (`*.py` / `*.ipynb`), ignoring docstring self-examples and commented-out lines.
4. **Abandonment evidence**: empty body (`pass` only), filename UNUSED/_OLD, or tags + docstring stating replaced/never used — not merely `UNFINISHED` on an otherwise active feature.

## Exclusion rules (do not catalog for removal)
- Soft TODOs / WIP comments inside live paths
- Tags that also include `WORKING`, `MAIN`, `ESSENTIAL`, `KINDA-WORKING`, `PROIMISING` (contradicts abandonment)
- `UNFINISHED` methods on active GUI/pipeline classes (e.g. Spike2DRaster dock helpers)
- Units with notebook/pipeline callers — e.g. `SingleArtistMultiEpochBatchHelpers` is tagged OLD/UNFINISHED but still used from Spike3D TwoNovel notebooks
- Vendored `External/` noise; commented-out decorators with no live symbol

## Execution steps (after plan approval)
1. Harvest all matching tags + UNUSED/_OLD filenames under PPC `src/`.
2. Resolve each to a symbol + line range (class/def/module).
3. Reference-check across PPC + Spike3D; classify `safe_delete` vs `review_pickle_compat` vs `exclude`.
4. Write `ppc_dead_code_catalog.json` with only `safe_delete` + `review_pickle_compat` in `entries` (excluded go to `excluded` audit list).
5. Stop — no source deletion; later removal script consumes this JSON.

## Known Tier-1 seeds (already verified directionally)
**Likely `safe_delete`:**
- Whole modules (no external imports found; only self-link between the two TimeCurves UNUSED files):
  - [`UNUSED_GLEpochRectPainterItem.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/Widgets/GLGraphicsItems/UNUSED_GLEpochRectPainterItem.py)
  - [`UNUSED_addRenderableActions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/Widgets/Mixins/TimeCurves/actions/UNUSED_addRenderableActions.py)
  - [`UNUSED_plotAction.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/GUI/PyQtPlot/Widgets/Mixins/TimeCurves/actions/UNUSED_plotAction.py)
  - [`_OLD_kdiba2025branch_reconstruction.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/_OLD_kdiba2025branch_reconstruction.py)
- [`InversionCount`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/heuristic_replay_scoring.py) (~L6915) — abandoned concept class; only self-docstring refs
- [`_build_filtered_sessions_for_PBE_epochs`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/EpochComputationFunctions.py) (~L883) — `UNFINISHED`+`UNUSED`, body is only `pass`

**Likely `review_pickle_compat` (catalog, do not auto-delete later without check):**
- [`GeneralDecoderDictDecodedEpochsDictResult`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/EpochComputationFunctions.py) (~L1078) — `DEPRICATED`, replaced by `GenericDecoderDictDecodedEpochsDictResult`
- `_DEP_ratemap_peaks` in PlacefieldDensityAnalysisComputationFunctions — still named in pipeline exclude lists

**Explicitly not seeds:** `SingleArtistMultiEpochBatchHelpers` / related chunked_2d OLD renderers (still notebook-used); MAIN+ESSENTIAL+UNUSED batch helpers; soft UNFINISHED GUI methods.

## Out of scope this pass
- Writing/running the removal script
- Scanning NeuroPy / pyPhoCoreHelpers / notebooks as sources of dead code (notebooks only used as **reference evidence**)
- Mass-deleting `PendingNotebookCode` staging helpers that are merely `UNFINISHED` but still called from paper notebooks