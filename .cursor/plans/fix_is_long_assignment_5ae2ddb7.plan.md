---
name: Fix is_Long assignment
overview: Correct the lap performance ground-truth `is_Long` column so it uses track identity (`maze_id`) instead of direction (`lap_dir`).
todos:
  - id: fix-is-long
    content: Change is_Long to (maze_id == 0) at ~5610 in DirectionalPlacefieldGlobalComputationFunctions.py
    status: completed
isProject: false
---

# Fix `is_Long` misassignment

## Bug
In [`DirectionalPlacefieldGlobalComputationFunctions.py`](h:/TEMP/Spike3DEnv_ExploreUpgrade/Spike3DWorkEnv/pyPhoPlaceCellAnalysis/src/pyphoplacecellanalysis/General/Pipeline/Stages/ComputationFunctions/MultiContextComputationFunctions/DirectionalPlacefieldGlobalComputationFunctions.py) `DecoderDecodedEpochsResult.build_lap_bin_by_bin_performance_analysis_df` (~5610):

```python
epochs_track_identity_marginal_df['is_Long'] = (epochs_track_identity_marginal_df['lap_dir'] > 0)
```

`lap_dir` is direction (`0=LR`, `1=RL`), so `estimation_correctness_track_ID` scores track-ID against the wrong label.

## Convention already used in the same function
- `maze_id`: `0=long`, `1=short` (see `maze_id_to_maze_name_map` elsewhere; `correct_decoder_idx = 2*maze_id + lap_dir`)
- Direction GT already correctly uses `is_LR_dir` for `estimation_correctness_track_dir`

## Change (one line)
Replace with:

```python
epochs_track_identity_marginal_df['is_Long'] = (epochs_track_identity_marginal_df['maze_id'] == 0)
```

Leave the surrounding `estimation_correctness_track_ID` / `estimation_correctness_track_dir` / `correct_decoder_idx` logic unchanged; they already consume `is_Long` / `is_LR_dir` / `maze_id` correctly once `is_Long` is fixed.

No other `is_Long = ... lap_dir` sites in this file. Scope is this single assignment only.