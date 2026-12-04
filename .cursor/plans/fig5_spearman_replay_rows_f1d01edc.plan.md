---
name: Fig5 spearman replay rows
overview: Extend Figure 5 load/merge to produce both heuristic- and `sig_spearman_z`-filtered PBE contrib paths, then add a notebook alternative that plots a 4-row mosaic (Laps | PBEs | Replays | spearman-Passing) with the same session/animal/sum export flow as the current heuristic-only block.
todos:
  - id: refactor-load-multi-filter
    content: Extract predicate join helper; extend load_fig5_time_bin_occupancy_contrib_decoded_seconds with pbe_filtered_configs + 7th return fig5_contrib_filtered_dfs
    status: completed
  - id: add-replays-row-helper
    content: Add Figure5.add_filtered_pbes_as_replays_row; SpearmanReplays display label in Figure5.main
    status: completed
  - id: notebook-4row-alt
    content: Update Fig5 load cell for heuristic+spearman configs; add alternative notebook block for 4-row session/animal/sum exports
    status: completed
isProject: false
---

# Figure 5: heuristic + spearman-Passing replay rows

## Goal

Add an **alternative** plotting path in [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb) (lines ~1–76) that keeps **Laps** and **all PBEs** unchanged, adds **Replays** from heuristic-passing PBE time bins, and adds a **fourth row** from **spearman-Passing** (`sig_spearman_z`) PBE time bins — aligned with Figure S8 labeling in [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (`FigureS8.ADDITIONAL_FILTER_LEGEND_LABELS['sig_spearman_z']` → `spearman-Passing`).

**Prerequisite (already in notebook):** Figure S8 shuffle cell registers `sig_spearman_z` in `additional_filter_predicates` via `included_shuffle_predicate_columns` (includes `'sig_spearman_z'`) and `process_loaded_shuffles(..., target_time_bin_size=0.075)` so predicates resolve on `all_sessions_ripple_time_bin_df` at the same tbin as Figure 5.

```mermaid
flowchart LR
  contrib[fig5_time_bin_contrib CSVs]
  ripple[all_sessions_ripple_time_bin_df]
  join[strict join keys]
  h[is_heuristic_passing]
  s[sig_spearman_z]
  all[dict key all]
  hf[heuristic-filtered]
  sf[spearman-filtered]
  mosaic[4-row occupancy dict]
  contrib --> join
  ripple --> join
  join --> h --> hf
  join --> s --> sf
  all --> mosaic
  hf --> mosaic
  sf --> mosaic
```

## 1. Generalize strict PBE filter in `Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds`

File: [`PhoDiba2023Paper.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py) (~9240–9373)

- Extract the join/filter tail (ripple constrain → coerce keys → full join assert → passing merge → `concat(laps, pbe_pass)`) into a nested helper or small `@classmethod` `_fig5_contrib_filtered_df_for_predicate(laps_contrib, pbe_contrib, ripple_tbin_df, join_keys, predicate_key, additional_filter_predicates) -> pd.DataFrame`.
- Add parameter:

  `pbe_filtered_configs: Sequence[Tuple[str, str]] = (('heuristic-filtered', 'is_heuristic_passing'),)`

  Each pair is `(decoded_seconds_by_session_dict key, additional_filter_predicates key)`.

- For **alternative load**, notebook passes both:

  `pbe_filtered_configs=(('heuristic-filtered', 'is_heuristic_passing'), ('spearman-filtered', 'sig_spearman_z'))`

- Per config: assert predicate exists; assert required ripple columns only for `is_heuristic_passing` (parent-epoch heuristic cols); run helper; `decoded_seconds_by_session_dict[config_key] = time_bin_contrib_df_to_session_nested_dicts(...)`.
- **Return tuple (backward compatible):**
  - Keep existing 6 outputs; keep `_fig5_contrib_heuristic_df` as the `heuristic-filtered` contrib frame.
  - Add 7th: `fig5_contrib_filtered_dfs: Dict[str, pd.DataFrame]` (keys = config keys).

Default behavior unchanged when notebook omits `pbe_filtered_configs` (only heuristic).

## 2. Add replay row helper (second row without resetting base dict)

File: same, after [`merge_heuristic_replays_into_occupancy_dict`](pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py:9554)

New classmethod, e.g. `add_filtered_pbes_as_replays_row(cls, occupancy_dict, decoded_filtered, replays_key: str) -> Dict`:

- `deepcopy` input occupancy dict (already has laps / PBEs / optional `Replays`).
- For each session/period, set `out[session][period][replays_key] = deepcopy(decoded_filtered[session][period]['PBEs'])`.
- Assert session/period/PBEs alignment (same pattern as merge helper).

Build 4-row dict:

```python
decoded_4row = Figure5.merge_heuristic_replays_into_occupancy_dict(
    decoded_seconds_by_session_dict['all'], decoded_seconds_by_session_dict['heuristic-filtered'], replays_key='Replays')
decoded_4row = Figure5.add_filtered_pbes_as_replays_row(
    decoded_4row, decoded_seconds_by_session_dict['spearman-filtered'], replays_key='SpearmanReplays')
```

## 3. Mosaic labels for 4th row

In `Figure5.main` (~8095), extend:

`_EPOCH_ROW_DISPLAY_LABELS: Dict[str, str] = {..., 'SpearmanReplays': 'spearman-Passing'}`

(`epoch_row_names` will explicitly list four keys; display label renders as S8 text.)

## 4. Notebook changes

File: [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb)

**Load cell** (~Figure 5 contrib load):

- Pass `pbe_filtered_configs` with heuristic + spearman.
- Unpack 7th return into `_fig5_contrib_filtered_dfs` (keep `_fig5_contrib_heuristic_df`).

**New alternative block** (duplicate/adapt current lines 1–76; do **not** remove existing 3-row heuristic-only exports unless you prefer one cell):

- Build `decoded_seconds_by_session_4row` as above.
- `Figure5.main(..., full_epoch_occupancy_seconds_dict_dict=decoded_seconds_by_session_4row, epoch_row_names=('laps', 'PBEs', 'Replays', 'SpearmanReplays'), split_by_session=True, pdf_export_path=...'_by_session_heuristic_and_spearman.pdf', ...)` with same kwargs as session plot (`session_track_bounds`, `_xbin_centers_by_session`, etc.).
- Mirror **by-animal** and **sum across animals** on `decoded_seconds_by_session_4row` with distinct export stems (`..._by_animal_heuristic_and_spearman`, `..._sum_across_animals_heuristic_and_spearman`).

Existing 3-row heuristic pipeline stays as-is for comparison.

## 5. Validation

- Re-run order: shuffle/significance predicates → Figure S8 parent-heuristic join → Figure 5 load → alternative plot cell.
- Expect console: two filter summaries (heuristic + spearman); 4-row figures; spearman row subset size typically differs from `Replays`.
- Assert failures should name missing `sig_spearman_z` or shuffle setup if shuffle cell was skipped.