---
name: Harden marginals fallback
overview: Harden `laps_all_epoch_bins_marginals_df` / `ripple_all_epoch_bins_marginals_df` so they recompute whenever any of the three required marginal tuples is missing, and fail clearly if the decoder result is absent instead of crashing on unpack/`AttributeError`.
todos:
  - id: ensure-helper
    content: Add _ensure_epoch_marginals_tuples that recomputes when any of the three tuples is None and guards missing decoder result
    status: completed
  - id: wire-properties
    content: Call the helper from laps_all_epoch_bins_marginals_df and ripple_all_epoch_bins_marginals_df before _build
    status: completed
isProject: false
---

# Harden incomplete property fallback

## Bug
In [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py), `laps_all_epoch_bins_marginals_df` / `ripple_all_epoch_bins_marginals_df` (~2671–2686) only recompute when `*_non_marginalized_decoder_marginals_tuple is None`, then `_build_all_epoch_bins_marginals_df` unpacks all three tuples. Partial state (directional/track still `None`) or a missing decoder result causes `TypeError` / `AttributeError`.

## Fix
In the same file, add a small private instance helper used by both properties:

```python
def _ensure_epoch_marginals_tuples(self, epoch_kind: str) -> None:
    # epoch_kind in {'laps', 'ripple'}
    # If any of the three tuples is None:
    #   require all_directional_{kind}_filter_epochs_decoder_result is not None
    #   else raise ValueError with a clear message
    #   else compute_marginals(...) and assign all three tuples onto self
```

Chosen approach: treat **any** of the three tuples being `None` as incomplete and recompute all three together (same as `perform_compute_marginals`), rather than attempting to rebuild from a partial set. Guard the decoder result before calling `.compute_marginals`.

Then simplify each property to:

1. `self._ensure_epoch_marginals_tuples('laps'|'ripple')`
2. `return self._build_all_epoch_bins_marginals_df(...)`

Reuse the existing `compute_marginals` kwargs already in those properties (laps: `lap_idx`/`lap_start_t` + transfer cols; ripple: `ripple_idx`/`ripple_start_t` + transfer cols).

No changes to `_build_all_epoch_bins_marginals_df`, `_compute_nonmarginalized_decoder_prob`, or agreement-stats Int64 behavior.