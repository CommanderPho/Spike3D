---
name: Animal track bounds export
overview: Inside `Figure5.export_decoded_occupancy_mosaics`, derive animal-averaged track bounds from `session_track_bounds` and pass them (with animal-keyed xbin centers) into the by-animal `Figure5.main` call. No new export kwarg.
todos:
  - id: compute-animal-bounds
    content: In export_decoded_occupancy_mosaics, when export_by_animal and session_track_bounds is set, compute animal-averaged bounds + animal-keyed xbin_centers and pass into by-animal main
    status: completed
  - id: notebook-call
    content: Leave export call as-is (session_track_bounds only); notebook animal_track_bounds_df cell stays exploratory / unused by export
    status: completed
isProject: false
---

# Add animal track bounds to Figure5 animal mosaics

## Context

[`Figure5.main`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) overlays endcaps by indexing `session_track_bounds` on column `session` and looking up `xbin_centers_by_session[session_name]` (`PhoDiba2023Paper.py:8157-8163`, `8518-8540`). By-animal export uses animal keys (`gor01`, …) from [`aggregate_session_nested_occupancy_by_animal`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) (`9683-9706`).

Today [`export_decoded_occupancy_mosaics`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py) only passes bounds into the **by-session** branch (`9766-9773`); the by-animal branch omits them.

**Decision:** do **not** add an `animal_track_bounds_df` kwarg. Derive it inside the export function from `session_track_bounds`.

```mermaid
flowchart LR
  sessBounds[session_track_bounds] --> bySess[Figure5.main by session]
  sessBounds --> avgAnimal["groupby animal mean"]
  avgAnimal --> normalize["session = animal"]
  xbinSess[xbin_centers_by_session] --> xbinAnimal[xbin_centers_by_animal]
  normalize --> byAnimal[Figure5.main by animal]
  xbinAnimal --> byAnimal
```

## Changes

### 1. `Figure5.export_decoded_occupancy_mosaics` in [`PhoDiba2023Paper.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/SpecificResults/PhoDiba2023Paper.py)

Signature unchanged (`session_track_bounds` + `xbin_centers_by_session` only).

When `export_by_animal` and `session_track_bounds is not None`:

1. **Ensure animal identity columns** on a copy of `session_track_bounds`:
   - If `animal` missing, run `AcrossSessionIdentityDataframeAccessor.split_session_key_col_to_fmt_animal_exper_cols(session_key_col='session')` (same as notebook).
2. **Average to animal rows** (same logic as the notebook cell):
   - Float cols mean: `long_outer_L` … `short_outer_R`
   - Elementwise mean for object cols: `long_notable_x`, `short_notable_x` (tuples), `loaded_track_limits` (dict of arrays), `new_cm_grid_bin_bounds` (extents) when present
   - Set `session = animal` so `Figure5.main` lookup matches animal group keys
3. **Build animal-keyed xbin centers** from `xbin_centers_by_session` via `cls.animal_from_session_name`; keep first array per animal. Assert `xbin_centers_by_session is not None` (same requirement as session overlays).
4. Pass into by-animal `cls.main(...)`: `session_track_bounds=animal_track_bounds_df`, `xbin_centers_by_session=xbin_centers_by_animal`.

Prefer a small private helper on `Figure5` (e.g. `_animal_track_bounds_from_session_track_bounds`) so the export method stays readable; keep helpers nested `_subfn_*` only if single-use and tiny.

Leave by-session / sum-across-animals branches unchanged.

Docstring: note that when `session_track_bounds` is provided, by-animal export auto-averages bounds over animal.

### 2. Notebook

No change required to the `export_decoded_occupancy_mosaics(...)` call — keep passing `session_track_bounds=session_track_bounds_df` and `xbin_centers_by_session=_xbin_centers_by_session`. The existing notebook cell that builds `animal_track_bounds_df` can remain for inspection; export no longer consumes it.
