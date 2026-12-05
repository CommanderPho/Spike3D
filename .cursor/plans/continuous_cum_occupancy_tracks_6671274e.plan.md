---
name: Continuous cum occupancy tracks
overview: Extend `figures_export_continuous_4decoder_rasters_and_context_completion_function` (`continuous_4decoder_gt_boxed` PNG) with full-session running-cumulative 4-way context and joint soft-occupancy panels (all time bins from continuous decode, not PBE-only), plus track endcap overlays via the same `_subfn_draw_track_endcap_overlay` pattern as the PBE export.
todos:
  - id: nest-helpers
    content: Add nested occupancy/endcap helpers + track_shape_drawing import inside continuous completion function
    status: completed
  - id: precompute-cum
    content: Precompute soft/cum occupancy + 4-way context cumulative mats from full-session decodes with Δt reset
    status: completed
  - id: render-gs
    content: Extend _subfn_render_time_chunk_figure GridSpec + imshow panels + endcap overlays on ax_post/ax_occ
    status: completed
  - id: kwargs-docs
    content: Wire kwargs (default on), docstring, function_attributes, callback_outputs; optional ProcessBatchOutputs recipe tweak
    status: completed
isProject: false
---

# Continuous 4-decoder cumulative occupancy tracks

## Target

[`figures_export_continuous_4decoder_rasters_and_context_completion_function`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py) (lines ~4678–5580) — output basename `*_continuous_4decoder_gt_boxed`.

**Reference implementation** (PBE concat export, same file ~5591–6250): cumulative context (`ax_cum_ctx`), cumulative joint soft occupancy (`ax_occ`), and `_subfn_draw_track_endcap_overlay` on posteriors + occupancy bands.

## Behavior

| Aspect | PBE figure (today) | Continuous figure (after change) |
|--------|-------------------|----------------------------------|
| Time axis | Concatenated PBE display bins | Wall-clock session time (`t_edges` from full-session decode) |
| Position posteriors | Per-PBE decode | Existing `continuous_4dec_data` (already full session @ `active_laps_decoding_time_bin_size`) |
| Soft occupancy | `P(x,d\|t)·dt` via `_subfn_event_joint_soft_occupancy_seconds` | Same helper on **all** continuous 1D posteriors (not PBE-filtered) |
| Cum. context | 4-way marginal @ PBE `dt` | 4-way marginal from **pseudo2D full-session decode @ `active_laps_decoding_time_bin_size`** (`build_non_marginalized_raw_posteriors`) |
| Δt reset | First post-Δ PBE index | First time-bin center ≥ `0.0` on delta-relative `t_edges` (matches existing `plot_t_delta == 0`) |
| Track lines | `_subfn_draw_track_endcap_overlay` | Same on **each decoder posterior** + **cum. soft occ** bands (no pseudo2D row on continuous figure) |
| Default | N/A (always on in PBE export) | **On** via `should_show_cumulative_occupancy_tracks=True` |

## New / kwargs (popped from `kwargs` like other display flags)

- `should_show_cumulative_occupancy_tracks: bool = True` — gates extra GridSpec rows + decode work
- `enable_track_endcap_overlays: bool = True` — same semantics as PBE export
- `endcap_platform_side_length: float = 22.0`
- `occupancy_cmap: str = 'magma'` — cum panel colormap (PBE uses same)

When tracks are disabled, layout and runtime match current behavior (no pseudo2D @ position `dt`).

## Implementation steps (single file)

**File:** [`batch_user_completion_helpers.py`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\pyPhoPlaceCellAnalysis\src\pyphoplacecellanalysis\General\Batch\BatchJobCompletion\UserCompletionHelpers\batch_user_completion_helpers.py)

### 1. Nested helpers inside continuous completion function (SLURM `inspect.getsource`-safe)

Copy/adapt from PBE block (~5928–5998):

- `_subfn_align_posterior_pos_rows`
- `_subfn_event_joint_soft_occupancy_seconds`
- `_subfn_resolve_track_boundary_positions` (+ local import `resolve_1D_track_boundary_x_positions`, `perform_add_1D_track_bounds_lines` from `pyphoplacecellanalysis.Pho2D.track_shape_drawing`)
- `_subfn_draw_track_endcap_overlay` (verbatim logic at 5971–5998)

Add one continuous-specific helper:

- `_subfn_cumsum_seconds_with_delta_reset(soft_mat, t_edges_or_centers, reset_t=0.0) -> NDArray` — running `nancumsum` along time with accumulator zeroed at first bin at/after Δt (same intent as PBE loops at 6474–6501 / 6510–6543).

### 2. Precompute cumulative tracks (after `continuous_4dec_data` + time offset, ~5435–5479)

When `eff_show_cum_tracks`:

1. **Soft joint occupancy** — `posts = {dn: continuous_4dec_data[dn]['posterior'] for dn in decoder_names}`; `occ_n_pos` from first decoder `xbin`; `soft_occ = _subfn_event_joint_soft_occupancy_seconds(..., time_bin_size=eff_pos_tbin, ...)`.
2. **Cum. soft occ** — `cum_soft_occ_seconds = _subfn_cumsum_seconds_with_delta_reset(soft_occ, t_centers)`; `occupancy_cum_vmax = nanmax`.
3. **4-way context** — decode `pseudo2D_decoder.decode_specific_epochs(..., single_global_epoch, decoding_time_bin_size=eff_pos_tbin)` (only when cum tracks on); `marg4 = build_non_marginalized_raw_posteriors(...)[0].p_x_given_n` → align to `(4, n_t)`; normalize per-bin to sum 1; multiply by `eff_pos_tbin`; cumsum with same Δt reset → `cum_context_seconds`, `context_cum_vmax`.
4. **Shared time reference** — use `continuous_4dec_data[decoder_names[0]]['t_edges']` for bin slicing in chunks; trim all mats to common `n_t = min(...)` if pseudo2D length differs slightly.
5. **Track boundaries** — `notable_x_by_track` via `_subfn_resolve_track_boundary_positions` when `enable_track_endcap_overlays`.
6. **occupancy_cmap** — `get_heatmap_cmap(occupancy_cmap_name, ...)`.

Log one line each (like PBE at 6504 / 6546): final totals, vmax, reset bin index.

### 3. Extend `_subfn_render_time_chunk_figure` (~5087–5300)

- Build `gs_height_ratios` **dynamically**: base decoder rows unchanged; optional PBE strip unchanged; when cum tracks on insert `0.14, 1.1, 0.14, 2.8` **above** bottom 75ms Track ID row (order: cum ctx → cum soft occ → context marginal), mirroring PBE stacking.
- Track `slot_cum_ctx`, `slot_occ`, `slot_ctx` from cumulative row list length.
- **Render panels** (slice `[b0:b1]` on time like existing posterior `imshow`):
  - `ax_cum_ctx`: `imshow(cum_context_seconds[:, b0:b1], extent=(t_edges[b0], t_edges[b1], 0, 4), cmap=occupancy_cmap, ...)`, white hlines at 1–3, y tick labels Long→…Short← on first chunk.
  - `ax_occ`: `imshow(cum_soft_occ_seconds[:, b0:b1], ...)`, white band separators every `n_occ_pos`, pseudo2D-style marginal labels; **endcap overlays** per decoder band via `_subfn_draw_track_endcap_overlay(ax_occ, notable_x_by_track, occ_track_key, decoder_xbins[decoder_names[0]], band_y0, band_y1)`.
- **Posterior endcaps** — after `ax_post.set_ylim`, if overlays enabled: `track_key` from `a_name` (`short` if name starts with `short` else `long`); call `_subfn_draw_track_endcap_overlay(ax_post, ...)`.
- Update title string on first chunk to mention cum ctx/soft occ when enabled.
- Bump default `figsize_height` modestly when cum tracks on (e.g. 16 → ~21) **or** rely on added `height_ratios` only — prefer slightly larger default `figsize_height` when flag true so panels stay readable.

### 4. Metadata + attributes

- Update function docstring (~4684) and `@function_attributes` `uses=[...]` to list new nested helpers.
- Optional `callback_outputs` keys: `should_show_cumulative_occupancy_tracks`, `occupancy_cum_vmax`, `context_cum_vmax`.

### 5. Batch recipe (optional, minimal)

[`ProcessBatchOutputs_qclus1246789_Only.ipy`](h:\TEMP\Spike3DEnv_ExploreUpgrade\Spike3DWorkEnv\Spike3D\ProcessBatchOutputs_qclus1246789_Only.ipy) — add to `completion_fn_override_kwargs` for continuous recipe: `should_show_cumulative_occupancy_tracks=True` (redundant if default True), `figsize_height=21.0`, `enable_track_endcap_overlays=True` so GL runs match notebook intent. Update recipe `description` one line.

## Data flow (continuous, cum tracks on)

```mermaid
flowchart TB
  decode1D[continuous_4dec_data posteriors all session]
  decodeP2D[pseudo2D decode at pos dt]
  softOcc[_subfn_event_joint_soft_occupancy_seconds]
  marg4[build_non_marginalized_raw_posteriors]
  cumSoft[cumsum with delta reset]
  cumCtx[normalize P d given t times dt cumsum reset]
  render[_subfn_render_time_chunk_figure imshow slices]
  endcaps[_subfn_draw_track_endcap_overlay]
  decode1D --> softOcc --> cumSoft --> render
  decodeP2D --> marg4 --> cumCtx --> render
  cumSoft --> endcaps
  decode1D --> endcaps
```

## Testing

- Re-run `figures_export_continuous_4decoder_rasters_and_context_completion_function` on one KDiba session (notebook cell or `ProcessBatchOutputs` `--only figures_export_continuous_4decoder_rasters_and_context`) with `--tbin 0.025`.
- Visual checks: cum panels align in time with posteriors across chunk seams; Δt bar aligns with cum reset; long/short endcap hlines visible on posteriors + bottom occ bands; disabling `should_show_cumulative_occupancy_tracks=False` restores prior PNG geometry.