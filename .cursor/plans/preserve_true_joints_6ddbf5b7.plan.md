---
name: Preserve true joints
overview: "Bug #3 is still present: perform_compute_marginals discards the true 4-way decoder tuples. Persist them, expose long_LR…short_RL on per-epoch DFs, and make the product helper alias true joints instead of inventing them."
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

# Preserve true decoder joints (bug #3 still open)

Confirmed still broken in [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py):
- `perform_compute_marginals` (~2737–2741) unpacks `laps_non_marginalized_decoder_marginals_tuple` / `ripple_*` into locals and never assigns to `self`
- `laps_all_epoch_bins_marginals_df` / `ripple_*` (~2642, ~2661) still only hstack `P_LR/P_RL/P_Long/P_Short`
- `_compute_nonmarginalized_decoder_prob` (~8309) still invents joints via `P_LR * P_Long`

Serialized fields for the tuples already exist (~2597–2601). Time-bin properties already assign correctly (~2679–2700).

## Approach

Align in-memory per-epoch DFs with the CSV/`compute_marginals` schema (`long_LR`…`short_RL` + 2-way marginals). Keep `P_Long_LR`… as aliases of those joints so existing metric merge maps keep working. Product path only for legacy DFs that lack joints.

```mermaid
flowchart LR
  computeMarginals[compute_marginals]
  persistTuples[self.non_marginalized_tuples]
  epochDf[all_epoch_bins_marginals_df]
  helper[_compute_nonmarginalized_decoder_prob]
  mld[most_likely_decoder_index]
  computeMarginals --> persistTuples
  persistTuples --> epochDf
  epochDf -->|"long_LR..short_RL"| helper
  helper -->|"alias to P_Long_LR.."| mld
```

## Changes (single file)

Primary: [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py)

### 1. Persist tuples in `perform_compute_marginals`

Assign third return values to `self`:
- `self.laps_non_marginalized_decoder_marginals_tuple = ...`
- `self.ripple_non_marginalized_decoder_marginals_tuple = ...`

Update the docstring `Updates:` list to mention these fields.

### 2. Enrich `*_all_epoch_bins_marginals_df`

In both properties, unpack the non-marginalized tuple and hstack in this order (match `reconstruction.py` / exported CSVs):
1. `non_marginalized_decoder_all_epoch_bins_marginal` → `long_LR`, `long_RL`, `short_LR`, `short_RL`
2. directional → `P_LR`, `P_RL`
3. track-identity → `P_Long`, `P_Short`
4. keep existing `lap_idx`/`ripple_idx`/`*_start_t`/`epoch_*` columns

If the non-marginalized tuple is missing on `self`, call `compute_marginals` once to populate it rather than falling back to product reconstruction.

### 3. Fix `perform_compute_specific_marginals` per-epoch branches (~2943–3000)

Same slim-DF bug: they unpack `_` for the third tuple. Capture the non-marginalized tuple and include `long_LR`…`short_RL` in the built DF for `laps` / `pbe` / `global` / `replay|ripple|non_pbe*` branches.

### 4. Rewrite `_compute_nonmarginalized_decoder_prob`

1. If `long_LR`…`short_RL` present → copy into `P_Long_LR`…`P_Short_RL`; argmax on true joints; treat all-zero/NaN rows as invalid (not index 0)
2. Else if `P_Long_LR`… already present → only compute `most_likely_decoder_index`
3. Else (legacy only) → current product path with a clear approximate/legacy comment

Call sites in `_subfn_compute_complete_df_metrics` / `_compute_all_df_score_metrics` stay; update the “why is this even needed?” comment to say the helper now aliases joints.

### Out of scope

- `pho_mld` product fallback for old collected CSVs
- NaN-sum / `is_Long←lap_dir` bugs
- No new tests unless asked

Batch HDF5 writers that dump `laps_all_epoch_bins_marginals_df` pick up the richer schema automatically.