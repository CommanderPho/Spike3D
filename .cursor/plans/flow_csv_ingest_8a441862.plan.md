---
name: flow CSV ingest
overview: Add a sibling AcrossSessionHelpers loader for `(posterior_flow_trajectories_df)` CSVs and wire a parallel post-hoc section in the paper archive notebook, without changing the existing spatial ingest.
todos:
  - id: flow-loader
    content: Add parse_posterior_flow_trajectories_filename + load_posterior_flow_trajectories_csvs in AcrossSessionResults
    status: completed
  - id: flow-loader-test
    content: Unittest for flow CSV parse / preferred tbin / cutoff
    status: completed
  - id: notebook-flow-section
    content: Add paper-notebook cells that load and soft-fail-browse flow CSVs after the spatial section
    status: completed
isProject: false
---

# Posterior-flow CSV ingest for the paper notebook

## Verdict

Yes. You need a new ingest path. [`load_spatial_subsequences_csvs`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py) only globs `*(spatial_subsequences_df)*.csv`, parses that file-type token, coerces spatial columns including `joint_subsequence_idx`, and dedupes on that column. Flow exports use `(posterior_flow_trajectories_df)` and have no joint index.

Do not overload the spatial loader. Add a sibling pair next to the spatial helpers (same discover → prefer tbin → newest date → read_csv → attach session metadata pattern).

## Loader

In [`AcrossSessionResults.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\AcrossSessionResults.py), immediately after `load_spatial_subsequences_csvs`:

- `parse_posterior_flow_trajectories_filename` — same Apogee fallback as spatial, but match `(posterior_flow_trajectories_df)`
- `load_posterior_flow_trajectories_csvs(collected_outputs_directory, preferred_tbin=0.025, cuttoff_date=None, debug_print=True)` — glob `*(posterior_flow_trajectories_df)*.csv`

Empty schema columns (plus session extras): `epoch_idx`, `parent_epoch_start`, `parent_epoch_stop`, `decoder_name`, `start_bin`, `end_bin`, `start_t`, `end_t`, `direction`, `n_bins`, `travel_cm`, `smoothness`, `detail`, `mean_coherence`, `score`.

Numeric coerce those metric columns. Filter finite `start_t < end_t`. Dedupe on `session_name`, `epoch_idx`, `decoder_name`, `start_t`, `end_t`.

Add a small unittest beside `tests/test_load_spatial_subsequences_csvs.py` (filename parse, preferred tbin, cutoff).

## Notebook

In [`PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), add a short section after the spatial posthoc cells (before Figure S2):

- Call `AcrossSessionHelpers.load_posterior_flow_trajectories_csvs(...)` with the same `collected_outputs_directory` / `cuttoff_date` / preferred tbin
- Soft-fail when empty (same pattern as spatial)
- Reuse `SpatialSubsequencePosthocExplorer.enrich_spatial_df` for animal/exper/duration (`is_concurrent` will stay False/absent-meaningful without joint windows — fine for flow)
- Optional `t_delta` join → `delta_aligned_parent_start`
- Lightweight scatter (score / travel_cm / smoothness) without a joint_subsequence dropdown

Leave the spatial section and `SpatialSubsequencePosthocExplorer` joint/steps browser alone. Dual-cmap PNGs are not ingested here (view on disk / collected_outputs).
