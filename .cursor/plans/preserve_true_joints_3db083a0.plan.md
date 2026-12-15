---
name: Preserve true joints
overview: Stop dropping Pseudo2D four-way decoder likelihoods from per-epoch marginal DFs; persist and export the true joints already computed by `compute_marginals`, and make `_compute_nonmarginalized_decoder_prob` consume those joints instead of inventing them via P(track)×P(dir).
todos:
  - id: persist-tuples
    content: Assign laps/ripple_non_marginalized_decoder_marginals_tuple in perform_compute_marginals
    status: completed
  - id: enrich-epoch-dfs
    content: Add long_LR..short_RL to laps/ripple_all_epoch_bins_marginals_df and perform_compute_specific_marginals per_epoch
    status: completed
  - id: rewrite-helper
    content: Rewrite _compute_nonmarginalized_decoder_prob to alias true joints; product only as legacy fallback; fix invalid-row argmax
    status: completed
  - id: update-comments
    content: Update call-site comments in _subfn_compute_complete_df_metrics to match new behavior
    status: completed
isProject: false
---

# Preserve true decoder joints in per-epoch marginals

## Problem

[`*_all_epoch_bins_marginals_df`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) only exposes `P_LR`/`P_RL`/`P_Long`/`P_Short`. Callers then reconstruct four-way masses with `_compute_nonmarginalized_decoder_prob` (`P_Long_LR = P_LR * P_Long`, …), which assumes direction ⊥ track and can flip `most_likely_decoder_index`.

True joints are already computed:
- [`DecodedFilterEpochsResult.perform_compute_marginals`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/Analysis/Decoder/reconstruction.py) builds `epochs_marginals_df` as `context_names` (`long_LR`…`short_RL`) + marginals (lines ~2062–2071)
- CSV export via `compute_and_export_marginals_df_csvs` already uses that full DF
- Fields `laps_non_marginalized_decoder_marginals_tuple` / `ripple_*` exist but `perform_compute_marginals` never assigns them to `self`

```mermaid
flowchart LR
  posterior[Pseudo2D posterior]
  joints[True long_LR..short_RL]
  marg[P_LR P_RL P_Long P_Short]
  product[Product reconstruction]
  mld[most_likely_decoder_index]
  posterior --> joints
  posterior --> marg
  marg --> product
  joints -->|correct path| mld
  product -->|current slim DF path| mld
```

## Chosen approach

Align the in-memory per-epoch property with the CSV/`compute_marginals` schema. Do not invent joints when they can be stored and exported.

Canonical joint column names: `long_LR`, `long_RL`, `short_LR`, `short_RL` (same as time-bin DFs, exported `*_marginals_df`, and `pho_mld` tier-1).

Keep `P_Long_LR`… as **aliases copied from** those joints inside the helper so existing metric merge maps (`decoder_name_to_decoder_probability_column_map`) keep working without a wide rename.

Legacy product path remains only when a DF truly lacks joints (old HDF5/CSV).

## Changes (single file focus)

Primary file: [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py)

### 1. Persist non-marginalized tuples

In `DirectionalPseudo2DDecodersResult.perform_compute_marginals` (~2737–2741), assign:

- `self.laps_non_marginalized_decoder_marginals_tuple = laps_non_marginalized_decoder_marginals_tuple`
- `self.ripple_non_marginalized_decoder_marginals_tuple = ripple_non_marginalized_decoder_marginals_tuple`

(same pattern as directional/track tuples; fields already exist at ~2597–2601).

### 2. Enrich `*_all_epoch_bins_marginals_df`

Rewrite `laps_all_epoch_bins_marginals_df` / `ripple_all_epoch_bins_marginals_df` (~2632–2669) to hstack:

1. `non_marginalized_decoder_all_epoch_bins_marginal` → columns `long_LR`, `long_RL`, `short_LR`, `short_RL`
2. directional all-epoch marginal → `P_LR`, `P_RL`
3. track-identity all-epoch marginal → `P_Long`, `P_Short`
4. existing index/start/`epoch_*` columns unchanged

Match the column order in `reconstruction.py` ~2062–2071. Require the non-marginalized tuple on `self` (now populated in step 1); if missing, fall back to reading it from a one-shot `compute_marginals` rather than product reconstruction.

Also fix the `perform_compute_specific_marginals` `per_epoch` branches (~2943–2971) that currently discard the third tuple and rebuild the slim 4-column DF.

### 3. Rewrite `_compute_nonmarginalized_decoder_prob` (~8309–8331)

Behavior:

1. If `long_LR`…`short_RL` present → copy into `P_Long_LR`…`P_Short_RL`; set `most_likely_decoder_index` via argmax on the true joints (treat all-zero/NaN rows as invalid like `pho_mld`, not as index 0).
2. Else if `P_Long_LR`… already present → only compute `most_likely_decoder_index`.
3. Else (legacy only) → current product path, with a clear comment that this is approximate.

Call sites in `_subfn_compute_complete_df_metrics` / `_compute_all_df_score_metrics` (~8426–8427, 8547, 8662–8663) stay as-is; they automatically get true joints once the property is fixed. Update the “why is this even needed?” comment (~8423–8425) to state that the helper now aliases joints rather than inventing them.

### 4. Out of scope / leave alone

- `pho_mld` product fallback for old collected CSVs without joints — still needed for legacy loads.
- Score metrics (radon/wcorr/pearson), heuristic/`ss2_*`, Figure 4–5 occupancy driven by true `P_Short` / collected `long_LR` columns.
- No new tests unless you ask.

Batch HDF5 writers that dump `laps_all_epoch_bins_marginals_df` ([`batch_user_completion_helpers.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Batch/BatchJobCompletion/UserCompletionHelpers/batch_user_completion_helpers.py) ~580–612) pick up the richer schema automatically after the property change.

## Expected outcome

- In-memory per-epoch DFs, batch HDF5, and metric merges carry real Pseudo2D decoder likelihoods.
- `most_likely_decoder_index` / `P_decoder` agree with `determine_non_marginalized_decoder_likelihoods`.
- Product reconstruction is only a legacy escape hatch.