---
name: Joint soft occupancy mode
overview: Add a `use_joint_P_x_d_given_t_occupancy` kwarg that jointly normalizes each time bin over all decoder×position cells before soft accumulation, wired through the Figure5 contrib→nested-dict path the paper notebook uses (export mosaics stays plot-only).
todos:
  - id: agg-joint-renorm
    content: Add use_joint_P_x_d_given_t_occupancy to time_bin_contrib_df_to_occupancy_long_df (per-row joint renorm before nansum)
    status: completed
  - id: thread-load-wrappers
    content: Thread kwarg through nested-dict wrappers and load_fig5_time_bin_occupancy_contrib_decoded_seconds
    status: completed
  - id: process-result-parity
    content: Add same kwarg to _process_result / compute_decoded_occupancy (joint soft decoder-split path)
    status: completed
  - id: notebook-toggle
    content: Wire toggle on notebook load_fig5_time_bin_occupancy_contrib_decoded_seconds call
    status: completed
isProject: false
---

# Joint soft \(P(x,d\mid t)\) occupancy mode

## Why not on `export_decoded_occupancy_mosaics`?

The cited notebook cell only plots. Per-bin soft mass lives in contrib `soft_occ_*_json` columns and is gone after `time_bin_contrib_df_to_occupancy_long_df` sums them. Joint renorm must run **per time-bin row before that sum**.

```mermaid
flowchart LR
  contrib[fig5_contrib soft_occ JSON]
  renorm["joint renorm over decoder x pos"]
  sum[nansum over t]
  nested[decoded_seconds_by_session_dict]
  export[export_decoded_occupancy_mosaics]
  contrib --> renorm --> sum --> nested --> export
```

## Behavior (default off)

When `use_joint_P_x_d_given_t_occupancy=True`:

1. For each contrib time-bin row, stack the four `soft_occ_{decoder}_json` vectors → `(n_decoders, n_pos)`.
2. Divide by `nansum` over all cells; rescale so total mass equals that row’s `time_bin_size` (empty/NaN bins stay zero).
3. Sum the renormalized vectors over rows as today → still decoder-split leaves `{decoder: (n_pos,)}`.

Idempotent on already-joint Pseudo2D contrib (sum already ≈ `dt`). Fixes independent-1D-like soft vectors that sum to ~`4·dt`. Measured / `most_likely_positions_1D` sources unchanged.

## Code changes — [PhoDiba2023Paper.py](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\SpecificResults\PhoDiba2023Paper.py)

### 1. Aggregator (primary for notebook)

In `time_bin_contrib_df_to_occupancy_long_df` (~L9126): add `use_joint_P_x_d_given_t_occupancy: bool = False`.

Replace the per-decoder independent `nansum` (~L9188–9195) with a path that, when the flag is on, loads all four soft vectors per row, jointly renorms, then accumulates into per-decoder `(n_pos,)` totals.

Thread the same kwarg through:

- `time_bin_contrib_df_to_session_nested_dicts` (~L9223)
- `load_time_bin_occupancy_contrib_csvs_to_session_nested_dicts` (~L9230)
- `load_fig5_time_bin_occupancy_contrib_decoded_seconds` (~L9274) — pass into every `time_bin_contrib_df_to_session_nested_dicts` / `time_bin_contrib_df_to_occupancy_long_df` call (~L9387–9391)

### 2. HDF5 / `_process_result` parity

In `_process_result` (~L7709) and `compute_decoded_occupancy` (~L7908): add the same kwarg (default `False`).

When True: joint-normalize stacked independent 1D posteriors to \(P(x,d\mid t)\), then soft-sum over \(t\) **per decoder** (keep `{decoder: (n_pos,)}` leaves). Reuse the existing joint-denom math (~L7790–7794). Still honor `use_most_likely_pos_only_pseudo_occupancy` after joint renorm (one-hot MAP on each decoder’s joint slice). When True, do not take the winner-decoder branch (`use_all_decoders_simultaneously_occupancy=False`).

### 3. Notebook wire-up

In [PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\EXTERNAL\PhoDibaPaper2024Book\PhoDibaPaper2024_FULL_ARCHIVE_2026-08-31.ipynb), on the `load_fig5_time_bin_occupancy_contrib_decoded_seconds(...)` call that builds `decoded_seconds_by_session_dict`: add a local toggle and pass it through, e.g.:

```python
use_joint_P_x_d_given_t_occupancy: bool = True  # or False to keep legacy soft sum
... = Figure5.load_fig5_time_bin_occupancy_contrib_decoded_seconds(
    ...,
    use_joint_P_x_d_given_t_occupancy=use_joint_P_x_d_given_t_occupancy,
)
```

Leave `export_decoded_occupancy_mosaics(...)` unchanged (plot-only). Toggle lives on the load cell so re-running load regenerates nested dicts for export.

## Out of scope

- Rewriting contrib CSVs at export time
- Changing `export_decoded_occupancy_mosaics` signature
- Changing measured / MAP occupancy sources
