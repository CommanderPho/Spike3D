---
name: posterior flow trajectories
overview: Add one self-contained function that finds and scores trajectories in a 1D posterior by 1D optical flow (column cross-correlation), so constant-velocity and smoothly accelerating sweeps both pass and jumps are down-weighted.
todos:
  - id: flow-fn
    content: Add detect_posterior_flow_trajectories (1D column cross-correlation, segment, score) as one function
    status: completed
  - id: flow-tests
    content: "Synthetic tests: linear ramp, sigmoid, jump penalty, diffuse empty, multi-decoder dict"
    status: completed
isProject: false
---

# Posterior optical-flow trajectory detector

## Choice

Use **1D posterior optical flow**, not Radon/Hough and not the existing behavioral `MomentumHelpers`.

Radon scores a single straight line, so a sigmoid fails it. `MomentumHelpers.perform_compute_momentum_vectors` in [PendingNotebookCode.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PendingNotebookCode.py) (~4931) is Savitzky–Golay on a position dataframe, and the decoded-PBE path already notes those epochs are too short for that filter. Column-to-column cross-correlation works on a `(n_pos, n_t)` posterior directly: a constant sweep is a steady lag, a sigmoid is a lag that changes smoothly, and a jump is either a weak match or a lag that breaks.

This does **not** replace `SpatialSubsequenceExtraction`. No batch wiring.

## Function

One public function in [heuristic_replay_scoring.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\Analysis\Decoder\heuristic_replay_scoring.py):

`detect_posterior_flow_trajectories(posterior, x_edges, time_bin_edges=None, coherence_min=0.35, max_abs_delta_v_cm=25.0, min_bins=3, max_lag_cm=80.0) -> pd.DataFrame`

- `posterior`: `(n_pos, n_t)`, or a `dict[decoder_name, (n_pos, n_t)]`. A dict is looped inside this same function and rows are tagged with `decoder_name`. No cross-decoder joint merge.
- Nested helpers stay inside the function so the detector is one callable.

```mermaid
flowchart LR
  post["p of x given t"]
  flow["lag of peak column correlation"]
  keep["coherence high and delta v small"]
  seg["contiguous runs"]
  score["length times coverage times smoothness times detail"]
  post --> flow --> keep --> seg --> score
```

### Flow

For each adjacent pair of columns, normalized cross-correlation over lags within `max_lag_cm`. `v_cm[t]` is the lag (cm) of the peak; `coherence[t]` is that peak value in `[0, 1]`. Expected position `mu[t]` is the probability-weighted bin center (for distance only).

A time step stays in a trajectory when `coherence >= coherence_min` and `|v[t] - v[t-1]| <= max_abs_delta_v_cm`. A constant ramp has `delta v ≈ 0`. A sigmoid has a changing but bounded `delta v`, so it stays one run. A teleport drops coherence or jumps `v` and splits or is dropped.

### Score

One row per run, columns: `decoder_name`, `start_bin`, `end_bin`, `start_t`, `end_t`, `direction` (`sign` of median `v`), `n_bins`, `travel_cm`, `smoothness`, `detail`, `mean_coherence`, `score`.

- `travel_cm`: path length of `mu` inside the run (space traversed).
- `smoothness`: `exp(-mean(|diff(v)|) / max_abs_delta_v_cm)`.
- `detail`: mean column peakiness `max(p) / sum(p)` (sharp mass, not a flat posterior).
- `score`: `n_bins * (travel_cm / track_length_cm) * smoothness * detail`.

Longer, smoother, sharper, and wider-ranging runs score higher. A jumpy run can be long and still score low because smoothness collapses.

## Tests

New [tests/test_posterior_flow_trajectories.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\tests\test_posterior_flow_trajectories.py), synthetic Gaussians on a fake track:

- Constant-velocity ramp → one run, `direction` matches the ramp, `score > 0`.
- Sigmoid (slow, fast, slow, same direction) → one run, not split into pieces.
- Same ramp with one large teleport in the middle → two runs, or one run whose `score` is below the clean ramp.
- Diffuse uniform posterior → no rows.
- Dict of two decoders → rows carry `decoder_name` and are otherwise independent.
