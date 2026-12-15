---
name: NaN-safe epoch marginals
overview: Stop one NaN time bin from wiping an epoch marginal by averaging only finite bins, and keep a fully masked epoch as NaN instead of a fake zero distribution.
todos:
  - id: add-epoch-aggregate-helper
    content: Add _aggregate_per_timebin_marginal_over_epoch (nansum + zero/nonfinite denom -> NaN)
    status: in_progress
  - id: wire-three-call-sites
    content: Use the helper in determine_directional_likelihoods, determine_long_short_likelihoods, and determine_non_marginalized_decoder_likelihoods
    status: pending
isProject: false
---

# NaN-safe epoch marginal aggregation

## What is wrong

In [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py), `determine_directional_likelihoods`, `determine_long_short_likelihoods`, and `determine_non_marginalized_decoder_likelihoods` collapse each epoch with:

```python
np.sum(v.p_x_given_n, axis=-1) / np.sum(v.p_x_given_n, axis=(-2, -1))
```

By then, `p_x_given_n` is already `(n_contexts, n_time_bins)`, one normalized column per time bin. A nan-filled low-spike column is all-NaN (`nansum` over space is 0, then `0/0` in `_normalize_per_timebin_context_marginal`). `np.sum` then makes the whole epoch NaN even when other bins are finite.

## Chosen fix

Add one `@classmethod` on `DirectionalPseudo2DDecodersResult`, `_aggregate_per_timebin_marginal_over_epoch(p_x_given_n)`, and use it at the three sites (~3620, ~3631, ~3643).

- Numerator: `np.nansum(..., axis=-1)` (mass per context).
- Denominator: `np.nansum(...)` over context and time.
- If the denominator is not finite or is 0 (every bin masked; `nansum` of all-NaN is 0), return a NaN vector of the context shape. An unguarded divide would yield zeros, and `argmax` would pick context 0.
- Finite, NaN-free epochs are unchanged: `nansum` equals `sum`, so the result stays the equal-weight mean of the time columns.

Leave `most_likely_*` / `argmax` as they are. Leave `build_generalized_non_marginalized_raw_posteriors` and `_normalize_per_timebin_context_marginal` alone; those are earlier per-bin steps, not this epoch collapse.
